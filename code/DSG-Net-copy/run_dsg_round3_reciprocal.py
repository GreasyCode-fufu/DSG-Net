"""Run live OCA retrieval, optional right-angle views and a same-seed DSG companion."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import ROTATION, apply_subtype, read_bank, save_case
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import unit_rows
from dsg_round2_memory_gate import Gate, apply, eligible
from dsg_round2_multiview_memory import gallery, tensors
from dsg_round2_views import DATA, CLASSES, SEEDS, view_tensor
from dsg_round3_companion import Companion, available_variants, fuse
from dsg_round3_graph import Graph, rerank, train_graph
from dsg_round3_orthogonal import Orientation
from dsg_round4_paired_policy import TURNS
from dsg_round4_turn_cascade import Cascade, needs_second
from models.dsg_tuning import Recipe, build
from models.dsg_warm import WARM, build_warm
from run_dsg_round2_local import gallery_for, raw_and_feature

BANKS = {"full_joint_views": "full_joint", "distill_views": "distill_blend"}


def load_checkpoint(path, sha, name, device):
    if sha256_file(path) != sha:
        raise ValueError(f"Checkpoint SHA-256 changed at {path}")
    model = build_warm(name) if name in WARM else build(Recipe())
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    model.to(device).eval()
    options = argparse.Namespace(weights=str(path), norm_mean=None, norm_std=None, run_meta=None)
    mean, std, source = evaluate.resolve_norm(options)
    return model, (tuple(mean), tuple(std)), source


def companion_record(spec, seed, root, expected):
    if spec.candidate in BANKS:
        x = read_bank(root / BANKS[spec.candidate], seed, "val")["metadata"]
        model, path, size = x["model"], x["checkpoint"], x.get("size", 224)
    else:
        if spec.candidate in ("blend35", "blend65"):
            amount = 0.35 if spec.candidate == "blend35" else 0.65
            root = Path("runs/round4/historical_blend_grid") / f"r2_full_decay_all_{amount}"
            roots = {seed: root}
        elif spec.candidate.startswith("r4_"):
            roots = {seed: Path("runs/round4/matched") / spec.candidate}
        else:
            roots = available_variants()[spec.candidate]
        file = roots[seed] / f"seed{seed}" / "val" / "provenance.json"
        x = json.loads(file.read_text())
        result = json.loads(file.with_name("results.json").read_text())
        model, path, size = x["architecture"], x["weights"], result.get("img_size", 224)
    if x["checkpoint_sha256"] != expected or x["seed"] != seed or x["split"] != "val":
        raise ValueError("Alternate DSG parameters do not match the archived validation checkpoint")
    return Path(path), model, size


def build_gallery(bank, history, spec):
    description = gallery(tensors(bank), "weighted", np.array(history["view_weights"]))
    store = gallery_for(bank, "mean", description)
    keep = store["labels"] < 2
    store["reference"], store["labels"] = store["reference"][keep], store["labels"][keep]
    return store, train_graph(store["reference"], spec.graph_k)


@torch.inference_mode()
def predict(primary, companion, images, store, context, history, spec, alpha, comp_spec, comp_alpha,
            orthogonal=None, share=0.0, companion_images=None, cascade=None):
    raw, descriptor = raw_and_feature(primary, images, "mean")
    p = softmax(raw.cpu().numpy().astype(np.float64), axis=1)
    raw_choice = p.argmax(1)
    scheduled = p.max(1) < 0.995
    conflict = np.zeros(len(p), dtype=bool)
    views_used = 0
    if scheduled.any() and (orthogonal is None or orthogonal.pooling == "supplement"):
        views_used = 3 * int(scheduled.sum())
        mask = torch.as_tensor(scheduled, device=images.device)
        weights = history["view_weights"]
        selected = images[mask]
        probability = p[scheduled] * weights[0]
        query = descriptor[mask] * weights[0]
        for view, weight in zip(ROTATION[1:], weights[1:], strict=True):
            logits, feature = raw_and_feature(primary, view_tensor(selected, view), "mean")
            branch = softmax(logits.cpu().numpy().astype(np.float64), axis=1)
            conflict[scheduled] |= raw_choice[scheduled] != branch.argmax(1)
            probability += weight * branch
            query += weight * feature
        p[scheduled] = probability
        descriptor[mask] = query

    if orthogonal is not None and share:
        use = (scheduled if orthogonal.pooling == "replace"
               else p.max(1) < orthogonal.threshold)
        if use.any():
            mask = torch.as_tensor(use, device=images.device)
            augmented = images[mask]
            probabilities, features = [], []
            for view in orthogonal.views:
                logits, feature = raw_and_feature(primary, view_tensor(augmented, view), "mean")
                probabilities.append(softmax(logits.cpu().numpy().astype(np.float64), axis=1))
                features.append(feature)
            p[use] = (1 - share) * p[use] + share * np.mean(probabilities, axis=0)
            if orthogonal.target == "both":
                descriptor[mask] = (1 - share) * descriptor[mask] + share * torch.stack(features).mean(0)
            views_used += len(orthogonal.views) * int(use.sum())

    if cascade is not None and share:
        choose = p.max(1) < cascade.threshold
        if choose.any():
            mask = torch.as_tensor(choose, device=images.device)
            reduced = images[mask]
            logits, feature = raw_and_feature(primary, view_tensor(reduced, cascade.start), "mean")
            alt = softmax(logits.cpu().numpy().astype(np.float64), axis=1)
            again = needs_second(p[choose], alt, cascade)
            if again.any():
                more = torch.as_tensor(again, device=images.device)
                remaining = TURNS[1 - TURNS.index(cascade.start)]
                logits2, feature2 = raw_and_feature(primary, view_tensor(reduced[more], remaining), "mean")
                alt[again] = 0.5 * (alt[again] + softmax(logits2.cpu().numpy().astype(np.float64), axis=1))
                feature[more] = 0.5 * (feature[more] + feature2)
            p[choose] = (1 - share) * p[choose] + share * alt
            strength = share * cascade.feature_weight
            descriptor[mask] = (1 - strength) * descriptor[mask] + strength * feature
            views_used += int(choose.sum()) + int(again.sum())

    p = apply_subtype(p, history["subtype_parameters"])
    gate = Gate("overall", 0.995, spec.trust, spec.neighbors)
    lookup = eligible(p, p, gate)
    if lookup.any():
        query = unit_rows((descriptor.cpu().numpy()[lookup] - store["center"]) / store["scale"])
        scores = rerank(query @ store["reference"].T, context, spec)
        votes = votes_from_similarity(scores, store["labels"], spec)
        p[lookup] = apply(p[lookup], votes, alpha, gate)[0]
    extra = 0
    if companion is not None and comp_alpha.any():
        if comp_spec.route == "always":
            route = np.ones(len(p), dtype=bool)
        else:
            threshold = 0.96 if comp_spec.route == "majority" else 0.995
            route = (p.max(1) < threshold) | conflict
        if route.any():
            selection = torch.as_tensor(route, device=images.device)
            alternate_images = images[selection] if companion_images is None else companion_images(route)
            logits = companion(alternate_images).float()
            alt = p.copy()
            alt[route] = softmax(logits.cpu().numpy().astype(np.float64), axis=1)
            p = fuse(p, alt, route, comp_alpha)
            extra = int(route.sum())
    return p, views_used, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--companion", type=Path)
    orth = parser.add_mutually_exclusive_group()
    orth.add_argument("--orthogonal", type=Path)
    orth.add_argument("--cascade", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    device = torch.device("cuda")
    for seed in SEEDS:
        anchor = history[seed]
        graph = json.loads((args.graph / f"seed{seed}" / "val" / "provenance.json").read_text())
        spec = Graph(**graph["fusion"])
        fitted = graph["parameters"]
        digest = anchor["checkpoint_sha256"]
        train = read_bank(args.bank_root / "multiview_embeddings", seed, "train")
        if (train["metadata"]["checkpoint_sha256"] != digest or graph["checkpoint_sha256"] != digest
                or fitted["train_sha256"] != train["sha256"]):
            raise ValueError("Training gallery, model or fitted graph checkpoint mismatch")
        primary, norm, source = load_checkpoint(Path(anchor["checkpoint"]), digest, "baseline", device)
        transform = evaluate.build_transform(224, *norm)
        store, context = build_gallery(train, anchor, spec)
        output = args.output / f"seed{seed}"
        output.mkdir()
        gallery_path = output / "gallery.npz"
        np.savez_compressed(gallery_path, **store)
        ortho, cascade_policy, share = None, None, 0.0
        neighbor_trust = fitted["trust"]
        if args.orthogonal:
            row = json.loads((args.orthogonal / f"seed{seed}" / "val" / "provenance.json").read_text())
            ortho = Orientation(**row["fusion"])
            if ortho.graph != spec.method or row["parameters"]["train_sha256"] != train["sha256"]:
                raise ValueError("Orthogonal fitting used a different anchor or gallery")
            share = float(row["parameters"]["view_share"])
            neighbor_trust = row["parameters"]["trust"]
        if args.cascade:
            row = json.loads((args.cascade / f"seed{seed}" / "val" / "provenance.json").read_text())
            if spec.method != "cosine" or row["parameters"]["train_sha256"] != train["sha256"]:
                raise ValueError("Cascade fitting used a different gallery")
            cascade_policy = Cascade(**row["fusion"])
            share = float(row["parameters"]["view_share"])
            neighbor_trust = row["parameters"]["memory_trust"]
        extra_model, extra_spec, extra_alpha, extra_digest = None, None, np.zeros(2), None
        alternate_transform = None
        if args.companion:
            row = json.loads((args.companion / f"seed{seed}" / "val" / "provenance.json").read_text())
            extra_spec = Companion(**row["fusion"])
            source = row["parameters"].get("reference_turn_policy")
            if source and (args.orthogonal is None or Path(source).name != args.orthogonal.name):
                raise ValueError("Companion fitting used a different orthogonal policy")
            if extra_spec.baseline != spec.method or row["parameters"]["train_sha256"] != train["sha256"]:
                raise ValueError("Companion fitting used a different anchor or gallery")
            extra_alpha = np.asarray(row["parameters"]["trust"])
            extra_digest = row["parameters"]["companion_checkpoint_sha256"]
            path, name, size = companion_record(extra_spec, seed, args.bank_root, extra_digest)
            extra_model, extra_norm, _ = load_checkpoint(path, extra_digest, name, device)
            if extra_norm != norm or size != 224:
                alternate_transform = evaluate.build_transform(size, *extra_norm)
        for split in ("val", "test"):
            paths, labels = evaluate.load_test_data(DATA / split, CLASSES)
            batches, additional, companion_calls = [], 0, 0
            for start in range(0, len(paths), args.batch_size):
                chunk = paths[start:start + args.batch_size]

                def load_images(items, preprocess):
                    images = []
                    for path in items:
                        with Image.open(path) as image:
                            images.append(preprocess(image.convert("RGB")))
                    return torch.stack(images).to(device)

                def extra_images(mask):
                    return load_images((p for p, keep in zip(chunk, mask, strict=True) if keep),
                                       alternate_transform)

                result, added, alternate = predict(
                    primary, extra_model, load_images(chunk, transform), store, context, anchor,
                    spec, neighbor_trust, extra_spec, extra_alpha, ortho, share,
                    extra_images if alternate_transform is not None else None, cascade_policy
                )
                batches.append(result)
                additional += added
                companion_calls += alternate
            bank = dict(paths=paths, labels=labels, sha256=None, metadata=dict(
                seed=seed, split=split, checkpoint=anchor["checkpoint"], checkpoint_sha256=digest,
                norm_source=source, model="baseline"))
            metrics = save_case(output / split, bank, np.concatenate(batches), cascade_policy or ortho or extra_spec or spec,
                                dict(graph=graph["fusion"], graph_trust=neighbor_trust,
                                     orthogonal_weight=share, orthogonal_provenance=str(args.orthogonal or ""),
                                     companion_provenance=str(args.companion or ""),
                                     train_sha256=train["sha256"], gallery_sha256=sha256_file(gallery_path),
                                     companion_trust=extra_alpha.tolist(),
                                     companion_checkpoint_sha256=extra_digest,
                                     actual_companion_forward_count=companion_calls),
                                1 + (additional + companion_calls) / len(paths))
            print("PASS live", seed, split, metrics["macro_f1"], metrics["auc_roc_macro"], flush=True)


if __name__ == "__main__":
    main()

"""Run a selected OCA-memory recipe directly from images and a training gallery."""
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
from dsg_round2_local_memory import LocalMemory, local_votes
from dsg_round2_memory import corrected, unit_rows
from dsg_round2_memory_gate import Gate, apply as apply_gate, eligible
from dsg_round2_multiview_memory import Invariant, gallery as pooled_gallery, tensors
from dsg_round2_probe import feature_bank
from dsg_round2_views import CLASSES, DATA, SEEDS, view_tensor
from models.dsg_tuning import Recipe, build


def gallery_for(bank, family, descriptors=None):
    train = feature_bank(bank, family) if descriptors is None else descriptors
    center = train.mean(0)
    scale = np.sqrt(train.std(0).clip(0.02))
    reference = unit_rows((train-center) / scale)
    return dict(center=center, scale=scale, reference=reference, labels=bank["labels"])


def from_feature(x, family):
    x = x.float()
    if family == "mean":
        return x.mean((-2, -1))
    if family == "spread":
        return x.std((-2, -1), correction=0)
    if family == "middle":
        return torch.cat((x.mean((-2, -1)), x.std((-2, -1), correction=0)), 1)
    raise ValueError(f"Unexpected OCA embedding family {family}")


@torch.inference_mode()
def raw_and_feature(model, images, family):
    features = []
    layer = model.oca2 if hasattr(model, "oca2") else model.stages[2]
    hook = layer.register_forward_hook(
        lambda _model, _inputs, x: features.append(from_feature(x, family))
    )
    try:
        logits = model(images)
    finally:
        hook.remove()
    return logits, features[0]


@torch.inference_mode()
def run_batch(model, images, gallery, historical, recipe, alpha, gate=None, disable_memory=False,
              invariant=None):
    logits, query_feature = raw_and_feature(model, images, recipe.embedding)
    mixed_query = invariant is not None and invariant.query != "raw"
    probabilities = softmax(logits.cpu().numpy().astype(np.float64), axis=1)
    uncertain = (np.zeros(len(probabilities), dtype=bool) if invariant is not None and invariant.single
                 else probabilities.max(1) < 0.995)
    if uncertain.any():
        device_mask = torch.as_tensor(uncertain, device=images.device)
        subset = images[device_mask]
        weights = historical["view_weights"]
        mixture = weights[0] * probabilities[uncertain]
        if mixed_query:
            descriptor = weights[0] * query_feature[device_mask]
        for name, weight in zip(ROTATION[1:], weights[1:], strict=True):
            transformed = view_tensor(subset, name)
            if mixed_query:
                extra_logits, extra_feature = raw_and_feature(model, transformed, recipe.embedding)
                descriptor += weight * extra_feature
            else:
                extra_logits = model(transformed)
            extra = extra_logits.cpu().numpy().astype(np.float64)
            mixture += weight * softmax(extra, axis=1)
        probabilities[uncertain] = mixture
        if mixed_query:
            if invariant.query == "conservative":
                descriptor = 0.5 * (query_feature[device_mask] + descriptor)
            query_feature[device_mask] = descriptor
    if historical["subtype_parameters"] is not None:
        probabilities = apply_subtype(probabilities, historical["subtype_parameters"])
    if disable_memory:
        return probabilities, 3 * int(uncertain.sum()), 0
    if gate is None:
        lookup = probabilities.max(1) < recipe.threshold
    elif gate.kind == "disagreement":
        conditional = Gate("conditional", gate.threshold, gate.trust, gate.neighbors)
        lookup = eligible(probabilities, probabilities, conditional)
    else:
        lookup = eligible(probabilities, probabilities, gate)
    if lookup.any():
        raw_features = query_feature.cpu().numpy()[lookup]
        query = unit_rows((raw_features-gallery["center"]) / gallery["scale"])
        votes = local_votes(gallery["reference"], query, gallery["labels"], recipe)
        if gate is None:
            probabilities[lookup] = corrected(probabilities[lookup], votes, alpha, recipe)
        else:
            probabilities[lookup], _ = apply_gate(probabilities[lookup], votes, alpha, gate)
    return probabilities, 3 * int(uncertain.sum()), int(lookup.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("select_from", type=Path, help="Complete local-memory candidate directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--embedding-root", type=Path, default=Path("runs/round2/embedding"))
    parser.add_argument("--stress", choices=("rot_p15","local_contrast","soft_denoise","zoom_in"))
    parser.add_argument("--disable-memory", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    historical = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    for seed in SEEDS:
        previous = historical[seed].copy()
        fitted = json.loads((args.select_from/f"seed{seed}/val/provenance.json").read_text())
        gate = invariant = None
        if "gallery" in fitted["fusion"]:
            invariant = Invariant(**fitted["fusion"])
            gate = Gate("overall",0.995,invariant.trust,invariant.neighbors)
            recipe = LocalMemory("mean", invariant.neighbors, "lesion", "cosine", "adaptive")
            if invariant.single:
                previous["subtype_parameters"] = fitted["parameters"]["subtype"]
        elif "kind" in fitted["fusion"]:
            gate = Gate(**fitted["fusion"])
            recipe = LocalMemory("mean", gate.neighbors, "lesion", "cosine", "adaptive")
        else:
            recipe = LocalMemory(**fitted["fusion"])
        if recipe.metric != "cosine":
            raise ValueError("This live runner accepts cosine galleries")
        alpha = fitted["parameters"]["trust"] if gate is not None else fitted["parameters"]["alpha"]
        train = read_bank(args.embedding_root, seed, "train")
        checkpoint = Path(previous["checkpoint"])
        checksum = sha256_file(checkpoint)
        if (checksum != previous["checkpoint_sha256"] or train["sha256"] != fitted["parameters"]["train_sha256"]
                or train["metadata"]["checkpoint_sha256"] != checksum):
            raise ValueError(f"Checkpoint or train gallery mismatch for {seed}")
        descriptors = None
        if invariant is not None:
            descriptors = pooled_gallery(tensors(train),invariant.gallery,np.array(previous["view_weights"]))
        gallery = gallery_for(train, recipe.embedding, descriptors)
        gallery_dir = args.output/f"seed{seed}"
        gallery_dir.mkdir()
        gallery_path = gallery_dir/"gallery.npz"
        np.savez_compressed(gallery_path, **gallery)
        model = build(Recipe())
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.to(device).eval()
        norm = argparse.Namespace(weights=str(checkpoint), norm_mean=None, norm_std=None, run_meta=None)
        mean, std, source = evaluate.resolve_norm(norm)
        transform = evaluate.build_transform(224, mean, std)
        for split in ("val", "test"):
            paths, labels = evaluate.load_test_data(DATA/split, CLASSES)
            total, queries, predicted = 0, 0, []
            for i in range(0, len(paths), 64):
                batch = []
                for path in paths[i:i+64]:
                    with Image.open(path) as image:
                        batch.append(transform(image.convert("RGB")))
                batch = torch.stack(batch).to(device)
                if args.stress is not None:
                    batch = view_tensor(batch,args.stress)
                result, extra, looked_up = run_batch(model, batch, gallery, previous, recipe, alpha, gate,
                                                     args.disable_memory, invariant)
                predicted.append(result)
                total += extra
                queries += looked_up
            bank = dict(paths=paths, labels=labels, sha256=None, metadata=dict(
                seed=seed, split=split, checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                norm_source=source, model="baseline"
            ))
            provenance = {**fitted["parameters"], "gallery_sha256": sha256_file(gallery_path),
                          "lookup_fraction": queries / len(paths),
                          "stress":args.stress, "memory_enabled":not args.disable_memory}
            metrics = save_case(gallery_dir/split, bank, np.concatenate(predicted), invariant or gate or recipe,
                                provenance, 1 + total/len(paths))
            print(seed, split, metrics["macro_f1"], metrics["auc_roc_macro"], flush=True)


if __name__ == "__main__":
    main()

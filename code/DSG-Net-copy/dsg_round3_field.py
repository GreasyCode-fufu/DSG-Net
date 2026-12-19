"""Restore surrounding tissue lost at the DSG centre crop and measure its value."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import apply_subtype, read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round3_graph import Graph, inputs
from dsg_round2_views import EXPECTED_SIZE, SEEDS
from models.dsg_tuning import Recipe, build
from run_dsg_trial import CLASSES, DATA

FIELDS = ("raw", "left", "right", "up", "down", "context", "whole")
OFFSETS = ((0, 0), (0, -12), (0, 12), (-12, 0), (12, 0))


@dataclass(frozen=True)
class Field:
    views: tuple
    threshold: float
    mode: str


def fields(image, mean, std):
    resized = TF.resize(image, 256, InterpolationMode.BILINEAR)
    width, height = resized.size
    top, left = round((height - 224) / 2), round((width - 224) / 2)
    crops = [TF.crop(resized, top + dy, left + dx, 224, 224) for dy, dx in OFFSETS]
    context = TF.resize(TF.center_crop(resized, 256), (224, 224), InterpolationMode.BILINEAR)
    whole = TF.resize(image, (224, 224), InterpolationMode.BILINEAR)
    return torch.stack([TF.normalize(TF.to_tensor(crop), mean, std)
                        for crop in (*crops, context, whole)])


@torch.inference_mode()
def extract(destination):
    destination.mkdir(parents=True, exist_ok=False)
    checkpoints = json.loads(Path("docs/SELECTED_MODEL.json").read_text())["trials"]
    for record in checkpoints:
        seed, weights = record["seed"], Path(record["weights"])
        digest = sha256_file(weights)
        if digest != record["checkpoint_sha256"]:
            raise ValueError("Original DSG checkpoint checksum changed")
        model = build(Recipe())
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model = model.cuda().eval()
        info = argparse.Namespace(weights=str(weights), norm_mean=None, norm_std=None, run_meta=None)
        mean, std, source = evaluate.resolve_norm(info)
        for split in ("val", "test"):
            paths, labels = evaluate.load_test_data(DATA / split, CLASSES)
            if len(set(paths)) != EXPECTED_SIZE[split]:
                raise ValueError("Unexpected dataset")
            rows = []
            for start in range(0, len(paths), 16):
                stack = []
                for path in paths[start:start + 16]:
                    with Image.open(path) as image:
                        stack.append(fields(image.convert("RGB"), mean, std))
                batch = torch.stack(stack).flatten(0, 1).cuda()
                rows.append(model(batch).float().reshape(-1, len(FIELDS), 3).cpu().numpy())
            meta = json.dumps(dict(seed=seed, split=split, checkpoint_sha256=digest,
                                   model="baseline", norm_source=source, size=224))
            np.savez_compressed(destination / f"seed{seed}_{split}.npz", paths=paths, labels=labels,
                                metadata=meta, views=FIELDS, logits=np.concatenate(rows))
            print("PASS", seed, split, flush=True)


def correct(base, alternative, selected, value, method):
    out = base.copy()
    p, q = base[selected], alternative[selected]
    if method == "linear":
        out[selected] = (1 - value) * p + value * q
    elif method == "log":
        out[selected] = softmax((1 - value) * np.log(p.clip(1e-12)) +
                                value * np.log(q.clip(1e-12)), axis=1)
    else:
        p_ratio = p[:, 1] / p[:, :2].sum(1)
        q_ratio = q[:, 1] / q[:, :2].sum(1)
        blend = (1 - value) * p_ratio + value * q_ratio
        lesion = p[:, :2].sum(1)
        out[selected] = np.column_stack(((1 - blend) * lesion, blend * lesion, p[:, 2]))
    return out


def compare(bank_root, input_root, output):
    output.mkdir(parents=True, exist_ok=False)
    history = {item["seed"]: item for item in json.loads(
        Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        anchor = history[seed]
        train, old, _, labels, similarities, base = inputs(bank_root, seed, anchor)
        neighbors = {s: votes_from_similarity(x, labels, Graph("cosine", 24, 0., "fixed"))
                     for s, x in similarities.items()}
        gate = Gate("overall", 0.995, "fixed")
        alpha = fit(base["val"][0], neighbors["val"], old["val"]["labels"], gate)
        p = {s: apply(v[0], neighbors[s], alpha, gate)[0] for s, v in base.items()}
        banks = {s: read_bank(input_root, seed, s) for s in old}
        for s, b in banks.items():
            if (b["metadata"]["checkpoint_sha256"] != anchor["checkpoint_sha256"]
                    or tuple(b["views"]) != FIELDS
                    or not np.array_equal(b["paths"], old[s]["paths"])
                    or not np.array_equal(b["labels"], old[s]["labels"])):
                raise ValueError("Unmatched alternate field")
        variants = {
            "horizontal": (1, 2),
            "vertical": (3, 4),
            "surround": (1, 2, 3, 4),
            "wide": (5,),
            "whole": (6,),
            "wide_whole": (5, 6),
        }
        y = np.arange(len(p["val"])), old["val"]["labels"]
        calibration = anchor["subtype_parameters"]
        for name, idx in variants.items():
            alt = {s: apply_subtype(softmax(b["logits"][:, idx], axis=2).mean(1), calibration)
                   for s, b in banks.items()}
            for threshold in (0.75, 0.9, 0.97):
                mask = {s: probs.max(1) < threshold for s, probs in p.items()}
                for mode in ("linear", "log", "subtype"):
                    recipe = Field(tuple(FIELDS[i] for i in idx), threshold, mode)

                    def loss(weight):
                        choice = correct(p["val"], alt["val"], mask["val"], weight, mode)
                        return -np.log(choice[y].clip(1e-12)).mean() + 0.008 * weight ** 2

                    weight = minimize_scalar(loss, bounds=(0., 0.65), method="bounded")
                    if not weight.success:
                        raise ValueError(weight.message)
                    value = float(weight.x) if weight.x > 1e-4 else 0.0
                    identifier = f"{name}_{threshold:g}_{mode}"
                    for s, bank in old.items():
                        probabilities = correct(p[s], alt[s], mask[s], value, mode)
                        count = base[s][1] + len(idx) * mask[s].mean()
                        provenance = dict(trust=value, subtype_trust=alpha.tolist(),
                                          field_sha256=banks[s]["sha256"], train_sha256=train["sha256"])
                        metric = save_case(output / identifier / f"seed{seed}" / s, bank,
                                           probabilities, recipe, provenance, count)
                        rows.append(dict(recipe=identifier, seed=seed, split=s, **metric))
        print("PASS comparison", seed, flush=True)
    write_ranking(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="mode", required=True)
    cache = options.add_parser("extract")
    cache.add_argument("destination", type=Path)
    grid = options.add_parser("compare")
    grid.add_argument("fields", type=Path)
    grid.add_argument("output", type=Path)
    grid.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.destination)
    else:
        compare(args.bank_root, args.fields, args.output)


if __name__ == "__main__":
    main()

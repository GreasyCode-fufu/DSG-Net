"""Evaluate localized and signed-power head pooling on the original DSG feature map."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from torch.nn import functional as F

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import apply_subtype, fit_subtype, ordered, read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight, source_probabilities
from dsg_round2_views import CLASSES, DATA, ROOT, SEEDS
from models.dsg_tuning import Recipe, build

POOLINGS = ("power2", "power3", "median", "central", "tile_mean", "tile_logmean", "tile_top",
            "strip_logmean", "patch_logmean", "patch_top")


def classify_feature_map(model, x):
    def head(features):
        return model.head(model.norm(features))

    def signed_power(power):
        positive = x.clamp_min(0).pow(power).mean((-2, -1)).pow(1 / power)
        negative = (-x).clamp_min(0).pow(power).mean((-2, -1)).pow(1 / power)
        return positive - negative

    def tokenize(features):
        return head(features.flatten(2).transpose(1, 2).contiguous())

    def logmean(scores):
        return torch.logsumexp(scores * 0.5, dim=1) * 2 - 2 * np.log(scores.shape[1])

    central = x[..., 1:-1, 1:-1].mean((-2, -1))
    powers = [head(signed_power(power)) for power in (2, 3)]
    median = head(x.flatten(2).median(-1).values)
    tiles = tokenize(F.avg_pool2d(x, 3, stride=2))
    strips = torch.cat((tokenize(x.mean(2, keepdim=True)), tokenize(x.mean(3, keepdim=True))), dim=1)
    patches = tokenize(x)
    tile_mean = tiles.softmax(2).mean(1).clamp_min(1e-12).log()
    tile_top = tiles.topk(3, dim=1).values.mean(1)
    patch_top = patches.topk(8, dim=1).values.mean(1)
    return torch.stack((*powers, median, head(central), tile_mean, logmean(tiles), tile_top,
                        logmean(strips), logmean(patches), patch_top), dim=1)


@torch.inference_mode()
def extract(output):
    output.mkdir(parents=True, exist_ok=False)
    records = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())["trials"]
    device = torch.device("cuda")
    for record in records:
        seed = record["seed"]
        weights = Path(record["weights"])
        if sha256_file(weights) != record["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint for seed {seed}")
        model = build(Recipe())
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.to(device).eval()
        norm = argparse.Namespace(weights=str(weights), norm_mean=None, norm_std=None, run_meta=None)
        mean, std, source = evaluate.resolve_norm(norm)
        transform = evaluate.build_transform(224, mean, std)
        for split in ("val", "test"):
            paths, labels = evaluate.load_test_data(DATA/split, CLASSES)
            logits = []
            features = []
            hook = model.stages[3].register_forward_hook(lambda _model, _inputs, output: features.append(output))
            try:
                for i in range(0, len(paths), 64):
                    images = []
                    for path in paths[i:i+64]:
                        with Image.open(path) as image:
                            images.append(transform(image.convert("RGB")))
                    raw = model(torch.stack(images).to(device))
                    variants = classify_feature_map(model, features.pop())
                    logits.append(torch.cat((raw[:, None], variants), 1).cpu().numpy())
            finally:
                hook.remove()
            info = dict(seed=seed, split=split, checkpoint=str(weights.resolve()),
                        checkpoint_sha256=record["checkpoint_sha256"], norm_source=source, model="baseline")
            np.savez_compressed(output/f"seed{seed}_{split}.npz", logits=np.concatenate(logits),
                                views=("raw", *POOLINGS), paths=paths, labels=labels, metadata=json.dumps(info))
            print(f"PASS seed {seed} {split}", flush=True)


@dataclass(frozen=True)
class Pooling:
    pool: str
    base: str
    mode: str
    threshold: float = 0.995


def recipes():
    for pool in POOLINGS:
        yield f"{pool}_direct", Pooling(pool, "native", "direct")
        for base in ("single", "round1"):
            for mode in ("mean", "subtype"):
                yield f"{pool}_{base}_{mode}", Pooling(pool, base, mode)
    for pool in ("power2", "tile_logmean", "strip_logmean", "patch_logmean"):
        yield f"{pool}_calibrated", Pooling(pool, "native", "calibrated")


def compare(bank_root, original_root, output):
    output.mkdir(parents=True, exist_ok=False)
    archived = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        banks = {s:read_bank(bank_root, seed, s) for s in ("val", "test")}
        originals = {s:read_bank(original_root, seed, s) for s in banks}
        for s, bank in banks.items():
            if (not np.array_equal(bank["paths"], originals[s]["paths"])
                    or not np.array_equal(bank["labels"], originals[s]["labels"])
                    or bank["metadata"]["checkpoint_sha256"] != archived[seed]["checkpoint_sha256"]):
                raise ValueError("Pool and reference mismatch")
        base = {s:source_probabilities(bank, archived[seed]) for s, bank in originals.items()}
        for name, recipe in recipes():
            p = {s:softmax(ordered(bank, (recipe.pool,))[:, 0], axis=1) for s, bank in banks.items()}
            labels = banks["val"]["labels"]
            if recipe.mode == "calibrated":
                fit = fit_subtype(p["val"], labels).tolist()
            elif recipe.base != "native":
                fit = fit_weight(base["val"][recipe.base][0], p["val"], labels, recipe)
            else:
                fit = None
            for s, bank in banks.items():
                result, count = p[s], 1.0
                if recipe.base != "native":
                    reference, count = base[s][recipe.base]
                    result = corrected(reference, result, fit, recipe)
                elif fit is not None:
                    result = apply_subtype(result, fit)
                params = {"fit": fit, "val_pool_bank_sha256": banks["val"]["sha256"]}
                score = save_case(output/name/f"seed{seed}"/s, bank, result, recipe, params, count)
                rows.append(dict(recipe=name, seed=seed, split=s, **score))
    write_ranking(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--original", type=Path, default=Path("runs/round2/original"))
    args = parser.parse_args()
    if args.output is None:
        extract(args.bank)
    else:
        compare(args.bank, args.original, args.output)


if __name__ == "__main__":
    main()

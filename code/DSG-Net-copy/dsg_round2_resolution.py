"""Compare native resolution and confidence-triggered high-resolution complement."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import (
    ROTATION, Fusion, apply_subtype, fit_subtype, fuse, ordered, read_bank, save_case, write_ranking,
)
from dsg_round2_memory import corrected, fit_weight, source_probabilities
from dsg_round2_views import SEEDS

SIZES = (256, 288, 336)


@dataclass(frozen=True)
class Resolution:
    sizes: tuple
    base: str
    alternate_views: str
    mode: str
    threshold: float = 0.995


def cases():
    for size in SIZES:
        for alt in ("raw", "rotation"):
            for calibrate in ("uncalibrated", "calibrated"):
                yield f"native_{size}_{alt}_{calibrate}", Resolution((size,), "native", alt, calibrate)
            for base in ("single", "round1"):
                for mode in ("mean", "log", "subtype"):
                    yield f"fuse_{size}_{alt}_{base}_{mode}", Resolution((size,), base, alt, mode)
    for sizes in ((256, 288), (288, 336), SIZES):
        for mode in ("mean", "log", "subtype"):
            yield f"fuse_{'_'.join(map(str, sizes))}_round1_{mode}", Resolution(sizes, "round1", "raw", mode)


def resolution_probabilities(bank, recipe):
    raw = softmax(ordered(bank, ("raw",))[:, 0], axis=-1)
    counts = np.ones(len(raw))
    if recipe.alternate_views == "raw":
        return raw, counts
    counts[raw.max(1) < 0.995] += 3
    probability, _ = fuse(ordered(bank, ROTATION), Fusion(ROTATION), np.array([0.5, 1/6, 1/6, 1/6]))
    return probability, counts


def combined(sizes, recipe):
    results = [resolution_probabilities(sizes[size], recipe) for size in recipe.sizes]
    predictions, counts = zip(*results, strict=True)
    px = sum(count * (size / 224)**2 for count, size in zip(counts, recipe.sizes, strict=True))
    return np.mean(predictions, axis=0), sum(counts), px


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    saved = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        root = args.bank_root
        original = {s:read_bank(root/"original", seed, s) for s in ("val", "test")}
        banks = {s:{n:read_bank(root/f"size_{n}", seed, s) for n in SIZES} for s in original}
        for s, reference in original.items():
            for size, data in banks[s].items():
                if (not np.array_equal(reference["paths"], data["paths"])
                        or not np.array_equal(reference["labels"], data["labels"])):
                    raise ValueError("Resolution experiments must share exact samples and labels")
                if (data["metadata"]["checkpoint_sha256"] != saved[seed]["checkpoint_sha256"]
                        or data["metadata"]["size"] != size):
                    raise ValueError(f"Unexpected checkpoint or grid size for {size} {seed} {s}")
        base = {s:source_probabilities(bank, saved[seed]) for s, bank in original.items()}
        for name, recipe in cases():
            views = {s:combined(data, recipe) for s, data in banks.items()}
            labels = original["val"]["labels"]
            if recipe.mode == "calibrated":
                fit = fit_subtype(views["val"][0], labels).tolist()
            elif recipe.base != "native":
                fit = fit_weight(base["val"][recipe.base][0], views["val"][0], labels, recipe)
            else:
                fit = None
            for s, bank in original.items():
                p, count, pixels = views[s]
                if recipe.base != "native":
                    anchor, visits = base[s][recipe.base]
                    selected = anchor.max(1) < recipe.threshold
                    p = corrected(anchor, p, fit, recipe)
                    count = visits + np.mean(count * selected)
                    pixels = visits + np.mean(pixels * selected)
                else:
                    if fit is not None:
                        p = apply_subtype(p, fit)
                    count, pixels = np.mean(count), np.mean(pixels)
                info = {"fit": fit, "relative_pixel_forwards": float(pixels),
                        "scale_bank_sha256": {n:banks[s][n]["sha256"] for n in recipe.sizes}}
                result = save_case(args.output/name/f"seed{seed}"/s, bank, p, recipe, info, float(count))
                rows.append(dict(recipe=name, seed=seed, split=s, **result))
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

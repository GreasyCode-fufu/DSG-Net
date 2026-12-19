"""Image-stratified bootstrap of paired macro-F1 for the three fixed seeds."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("candidate", type=Path)
parser.add_argument("--baseline", type=Path, default=Path("runs/probes/baseline"))
args = parser.parse_args()
baseline, candidate = args.baseline, args.candidate
classes = ["Benign_lesions", "Malignant_lesions", "body_of_stomach_normal"]
seeds = (42, 43, 44)

def read(folder, seed):
    with (folder / f"seed{seed}/test/predictions.csv").open(newline="") as handle:
        return {r["image_path"]: (classes.index(r["true_label"]), classes.index(r["pred_label"]))
                for r in csv.DictReader(handle)}

truths = None
keys = None
base, best = [], []
for seed in seeds:
    original, tuned = read(baseline, seed), read(candidate, seed)
    if keys is None:
        keys = sorted(original)
    assert len(keys) == len(original) == len(tuned) == 576
    assert set(original) == set(tuned) == set(keys)
    labels = [original[k][0] for k in keys]
    assert labels == [tuned[k][0] for k in keys]
    if truths is None:
        truths = np.asarray(labels)
    assert np.array_equal(truths, labels)
    base.append([original[k][1] for k in keys])
    best.append([tuned[k][1] for k in keys])

def macro_f1(confusion):
    return (2 * np.diagonal(confusion, axis1=-2, axis2=-1)
            / (confusion.sum(-1) + confusion.sum(-2))).mean(axis=-1)

baseline_codes = 3 * truths + np.asarray(base)
candidate_codes = 3 * truths + np.asarray(best)


def paired_score(sample):
    def confusion(codes):
        return np.stack([np.bincount(row[sample], minlength=9).reshape(3, 3) for row in codes])

    return float((macro_f1(confusion(candidate_codes)) - macro_f1(confusion(baseline_codes))).mean() * 100)


rng = np.random.default_rng(42)
indices = [np.flatnonzero(truths == label) for label in range(3)]
differences = [paired_score(np.concatenate([rng.choice(rows, size=len(rows)) for rows in indices]))
               for _ in range(10000)]
result = {
    "candidate": str(candidate),
    "baseline": str(baseline),
    "fixed_seeds": list(seeds),
    "resampling_unit": "test image, shared across seeds; stratified by true class",
    "resamples": len(differences),
    "bootstrap_seed": 42,
    "test_delta_macro_f1_pp": paired_score(np.arange(len(keys))),
    "descriptive_percentile_interval_95_pp": np.quantile(differences, [0.025,0.975]).tolist(),
    "interpretation": "Descriptive within the reused selection split, not independent generalization evidence",
}
print(json.dumps(result, indent=2))

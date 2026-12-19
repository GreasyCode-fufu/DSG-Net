"""Audit paired per-class test decisions for two DSG-Net recipes."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SEEDS = (42, 43, 44)


def load_predictions(folder):
    with (folder / "predictions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["image_path"]: row for row in rows}
    if len(indexed) != 576 or len(rows) != len(indexed):
        raise ValueError(f"Expected 576 distinct test examples in {folder}")
    return indexed


def compare(baseline, candidate, seed):
    base_dir, candidate_dir = (folder / f"seed{seed}" / "test" for folder in (baseline, candidate))
    base = load_predictions(base_dir)
    tuned = load_predictions(candidate_dir)
    if base.keys() != tuned.keys():
        raise ValueError(f"Unmatched test samples for seed {seed}")

    changes = {}
    for image, reference in base.items():
        expected = reference["true_label"]
        result = tuned[image]
        if expected != result["true_label"]:
            raise ValueError(f"Conflicting test label for {image}")
        before = reference["pred_label"] == expected
        after = result["pred_label"] == expected
        counts = changes.setdefault(expected, Counter())
        counts.update(samples=1, baseline_correct=int(before), candidate_correct=int(after),
                      corrected=int(after and not before), regressed=int(before and not after))

    result_before, result_after = (json.loads((folder / "results.json").read_text())
                                   for folder in (base_dir, candidate_dir))
    return {
        "seed": seed,
        "macro_f1_before": result_before["macro_f1"],
        "macro_f1_after": result_after["macro_f1"],
        "mean_views_per_image": result_after.get("mean_views_per_image", result_after.get("efficiency", {}).get("mean_views_per_image", 1)),
        "by_class": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    rows = [compare(args.baseline, args.candidate, seed) for seed in SEEDS]
    print(json.dumps({"baseline": str(args.baseline), "candidate": str(args.candidate),
                      "seeds": rows}, indent=2))


if __name__ == "__main__":
    main()

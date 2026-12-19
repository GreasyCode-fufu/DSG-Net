"""Rank complete, split-matched Round 3 configurations and record provenance."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from consensus_manifest import sha256_file
from dsg_round2_fusion import METRICS
from dsg_round2_views import CLASSES, EXPECTED_SIZE, SEEDS

REFERENCE = Path("runs/round2/live_multiview")
BATCH = Path("runs/round3")
SPLITS = ("val", "test")
TRAIN_BATCHES = {
    "orientation": ("orient_control", "orient_oca", "orient_dose", "orient_joint"),
    "orientation_augmented": ("augmented_control", "augmented_joint"),
    "orientation_restart": ("restart_control", "restart_joint"),
    "hierarchy": ("hierarchy_aux", "hierarchy_lesion", "hierarchy_full"),
    "spectral": ("spectral_oca", "spectral_dose", "spectral_joint"),
    "scaling": ("small_control", "small_joint"),
    "mil": ("mil_aux", "mil_mean", "mil_soft"),
    "style": ("style_control", "style_stat", "style_low"),
    "ema": ("ema_control", "ema_joint"),
    "resolution_training": ("high_control", "high_joint"),
}


def sources(batch):
    yield "round2", "weighted_views_36_fixed", {seed: REFERENCE for seed in SEEDS}
    for group, model in (("r2_full", "r2_full_decay"), ("r2_relations", "r2_rel_joint")):
        yield "train_controls", model, {42: Path("runs") / group / model,
                                        43: Path("runs") / group / model,
                                        44: batch / "train_controls" / model}
    for group, names in TRAIN_BATCHES.items():
        for suffix in names:
            model = f"r3_{suffix}"
            yield group, model, {seed: batch / group / model for seed in SEEDS}
    for parent in sorted(batch.glob("*_grid")):
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir()):
            if child.is_dir() and any((child / f"seed{seed}").is_dir() for seed in SEEDS):
                yield parent.name, child.name, {seed: child for seed in SEEDS}


def load_prediction(path, split):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    truth = {r["image_path"]: r["true_label"] for r in rows}
    if len(rows) != EXPECTED_SIZE[split] or len(rows) != len(truth):
        raise ValueError("Missing or duplicated predictions")
    probability = np.array([[float(r[f"prob_{c}"]) for c in CLASSES] for r in rows])
    if (not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1
            or not np.allclose(probability.sum(1), 1, rtol=0, atol=2e-6)):
        raise ValueError("Invalid predicted probabilities")
    return truth


def verify(directory, seed, split, expected):
    pred_path = directory / "predictions.csv"
    truth = load_prediction(pred_path, split)
    if truth != expected:
        raise ValueError("Dataset paths or labels differ from the paired incumbent")
    metric_path = directory / "results.json"
    provenance_path = directory / "provenance.json"
    metrics = json.loads(metric_path.read_text())
    provenance = json.loads(provenance_path.read_text())
    if (metrics["n_total"] != ENDPOINTS[split] or provenance["seed"] != seed
            or provenance["split"] != split or len(provenance["checkpoint_sha256"]) != 64):
        raise ValueError("Invalid result provenance")
    metrics.setdefault("overall_accuracy", metrics.get("accuracy"))
    result = {name: float(metrics[name]) for name in METRICS}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Invalid metrics")
    result["views"] = metrics.get("mean_views_per_image",
                                  metrics.get("efficiency", {}).get("mean_views_per_image", 1.0))
    return dict(seed=seed, split=split, **result, checkpoint_sha256=provenance["checkpoint_sha256"],
                predictions_sha256=sha256_file(pred_path), metrics_sha256=sha256_file(metric_path),
                source=str(directory))


ENDPOINTS = {s: EXPECTED_SIZE[s] for s in SPLITS}


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=Path, default=BATCH)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    truth = {s: load_prediction(REFERENCE / "seed42" / s / "predictions.csv", s) for s in SPLITS}
    ranking, per_seed, partial = [], [], []
    for family, recipe, roots in sources(args.batch):
        config = dict(family=family, recipe=recipe)
        rows, issues = [], {}
        for seed, root in roots.items():
            for split in SPLITS:
                try:
                    result = verify(root / f"seed{seed}" / split, seed, split, truth[split])
                    rows.append({**config, **result})
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    issues[f"{seed}_{split}"] = str(exc)
        for seed in SEEDS:
            hashes = {row["checkpoint_sha256"] for row in rows if row["seed"] == seed}
            if len(hashes) > 1:
                issues[str(seed)] = "Validation and evaluation checkpoints differ"
        if issues:
            if family == "round2":
                raise ValueError(issues)
            partial.append(dict(**config, completed=[dict(seed=r["seed"], split=r["split"],
                                                          source=r["source"]) for r in rows],
                                issues=issues))
            continue
        checks = [row for row in rows if row["split"] == "test"]
        rank = {m: mean(x[m] for x in checks) for m in (*METRICS, "views")}
        rank["val_macro_f1"] = mean(x["macro_f1"] for x in rows if x["split"] == "val")
        ranking.append(dict(**config, **rank))
        per_seed.extend(rows)
    previous = next(x for x in ranking if x["family"] == "round2")
    for row in ranking:
        row["delta_macro_f1_pp"] = 100 * (row["macro_f1"] - previous["macro_f1"])
        row["delta_auc_pp"] = 100 * (row["auc_roc_macro"] - previous["auc_roc_macro"])
    ranking.sort(key=lambda x: (-x["macro_f1"], -x["auc_roc_macro"], x["views"]))
    write_rows(args.output / "ranking.csv", ranking)
    write_rows(args.output / "per_seed.csv", per_seed)
    (args.output / "partial_configurations.json").write_text(json.dumps(partial, indent=2) + "\n")
    selection = dict(complete=len(ranking) - 1, partial=len(partial),
                     best=ranking[0], previous=previous)
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()

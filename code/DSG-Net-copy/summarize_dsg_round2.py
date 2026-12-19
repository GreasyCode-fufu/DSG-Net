"""Archive complete round-two configurations and compare them with the prior winner."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from dsg_round2_fusion import METRICS
from dsg_round2_views import SEEDS

RUNS = Path("runs")
AUDIT = Path("audit/round2")
SPLITS = ("val", "test")
BASELINE = RUNS / "view_budget/rotate_fit_gate995"
EXPECTED = {"val": 427, "test": 576}


def candidate_paths():
    yield "round1", BASELINE
    for grid in sorted((RUNS/"round2").glob("*/ranking.csv")):
        with grid.open(newline="") as handle:
            for row in csv.DictReader(handle):
                yield grid.parent.name, grid.parent/row["recipe"]
    for folder in sorted(RUNS.glob("r2_*/*")):
        if all((folder/f"seed{s}"/"test"/"results.json").is_file() for s in SEEDS):
            yield folder.parent.name, folder


def metrics_and_artifacts(folder):
    results = {}
    for split in SPLITS:
        for seed in SEEDS:
            path = folder/f"seed{seed}"/split
            files = [path/name for name in ("results.json", "provenance.json", "predictions.csv")]
            if not all(file.is_file() and file.stat().st_size for file in files):
                return None
            try:
                stats = json.loads(files[0].read_text())
                json.loads(files[1].read_text())
            except json.JSONDecodeError:
                return None
            if stats["n_total"] != EXPECTED[split]:
                raise ValueError(f"Unexpected sample count in {path}")
            if "overall_accuracy" not in stats:
                stats["overall_accuracy"] = stats["accuracy"]
            stats["views"] = stats.get("mean_views_per_image",
                                       stats.get("efficiency", {}).get("mean_views_per_image", 1.))
            results[split, seed] = {k: stats[k] for k in (*METRICS, "views")}
    return results


def archive_case(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for seed in SEEDS:
            folder = source/f"seed{seed}"/split
            for name in ("results.json", "provenance.json"):
                target = destination/f"{split}{seed}_{name}"
                data = folder/name
                if data.is_file() and (not target.exists() or data.read_bytes() != target.read_bytes()):
                    target.write_bytes(data.read_bytes())
    for seed in SEEDS:
        training = source.parent/"training"/source.name/f"seed{seed}"/source.name
        for name in ("run_meta.json", "train_log.csv"):
            item = training/name
            if item.is_file():
                (destination/f"seed{seed}_{name}").write_text(item.read_text())


def csv_write(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    base = metrics_and_artifacts(BASELINE)
    ranks, by_seed, deltas = [], [], []
    for batch, folder in candidate_paths():
        data = metrics_and_artifacts(folder)
        if data is None:
            continue
        recipe = folder.name
        archive_case(folder, AUDIT/batch/recipe)
        for (split, seed), values in data.items():
            by_seed.append(dict(batch=batch, recipe=recipe, split=split, seed=seed, **values))
        for split in SPLITS:
            for metric in METRICS:
                points = [data[split,s][metric] for s in SEEDS]
                difference = [data[split,s][metric]-base[split,s][metric] for s in SEEDS]
                deltas.append(dict(batch=batch, recipe=recipe, split=split, metric=metric,
                                   mean=mean(points), std=stdev(points), delta_pp=100*mean(difference),
                                   improved_seeds=sum(d > 0 for d in difference)))
        scores = {k:mean(data["test",s][k] for s in SEEDS) for k in (*METRICS,"views")}
        ranks.append(dict(batch=batch, recipe=recipe, **scores,
                          delta_macro_f1_pp=100*(scores["macro_f1"]-mean(base["test",s]["macro_f1"] for s in SEEDS)),
                          delta_auc_pp=100*(scores["auc_roc_macro"]-mean(base["test",s]["auc_roc_macro"] for s in SEEDS)),
                          val_macro_f1=mean(data["val",s]["macro_f1"] for s in SEEDS),
                          test_metrics_above_round1=sum(r["delta_pp"] > 0 for r in deltas[-len(METRICS):])))
    ranks.sort(key=lambda row:(-row["macro_f1"], -row["auc_roc_macro"], row["views"]))
    csv_write(AUDIT/"ranking.csv", ranks)
    csv_write(AUDIT/"per_seed.csv", by_seed)
    csv_write(AUDIT/"paired.csv", deltas)
    print(f"{len(ranks)-1} new complete configurations")
    for r in ranks[:8]:
        print(r["batch"], r["recipe"], f'F1={r["macro_f1"]:.6f}', f'AUC={r["auc_roc_macro"]:.6f}',
              f'vs round 1 (pp)={r["delta_macro_f1_pp"]:+.4f}')


if __name__ == "__main__":
    main()

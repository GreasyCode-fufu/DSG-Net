import csv
import json
from pathlib import Path
from statistics import mean, stdev

metrics = "macro_f1 accuracy weighted_f1 balanced_accuracy auc_roc_macro macro_sensitivity macro_specificity kappa mcc".split()
seeds = (42, 43, 44)
base = Path("runs/probes/baseline")

def load(folder):
    paths = [folder / f"seed{s}" / split / "results.json" for split in ("val", "test") for s in seeds]
    return [json.loads(p.read_text()) for p in paths] if all(p.exists() for p in paths) else []

baseline = load(base)
destination = Path("audit")
destination.mkdir(exist_ok=True)
rows, ranking, each = [], [], []
for folder in sorted(Path("runs").glob("*/*")):
    scores = load(folder)
    if not scores:
        continue
    batch, model = folder.parts[-2:]
    commit_file = folder.parent / "commit.txt"
    if commit_file.is_file():
        (destination / batch).mkdir(exist_ok=True)
        (destination / batch / "commit.txt").write_text(commit_file.read_text())
    for seed in seeds:
        weight_meta = folder.parent / "weights" / model / f"seed{seed}" / "run_meta.json"
        if weight_meta.is_file():
            archive = destination / batch / model
            archive.mkdir(parents=True, exist_ok=True)
            (archive / f"seed{seed}_interpolation.json").write_text(weight_meta.read_text())
        training = folder.parent / "training" / model / f"seed{seed}" / model
        if not training.is_dir():
            continue
        archive = destination / batch / model
        archive.mkdir(parents=True, exist_ok=True)
        for source_name, archive_name in (("run_meta.json", "training.json"), ("train_log.csv", "train.csv")):
            source = training / source_name
            if source.is_file():
                (archive / f"seed{seed}_{archive_name}").write_text(source.read_text())
    for i, score in enumerate(scores):
        split, seed = ("val" if i < 3 else "test"), seeds[i % 3]
        assert score["n_total"] == (427 if i < 3 else 576)
        each.append(dict(batch=batch, model=model, split=split, seed=seed, **{k: score[k] for k in metrics}))
        p = destination / batch / model
        p.mkdir(parents=True, exist_ok=True)
        for name in ("results.json", "provenance.json"):
            f = folder / f"seed{seed}" / split / name
            if f.exists():
                (p / f"{split}{seed}_{name}").write_text(f.read_text())
    for split, indices in (("val", range(3)), ("test", range(3, 6))):
        for k in metrics:
            values = [scores[i][k] for i in indices]
            diff = [scores[i][k] - baseline[i][k] for i in indices]
            rows.append(dict(batch=batch, model=model, split=split, metric=k, mean=mean(values),
                             std=stdev(values), delta_pp=100 * mean(diff), positive=sum(x > 0 for x in diff)))
    ranking.append(dict(batch=batch, model=model, macro_f1=mean(r["macro_f1"] for r in scores[3:]),
                        auc=mean(r["auc_roc_macro"] for r in scores[3:]),
                        improved=sum(r["delta_pp"] > 0 for r in rows[-9:])))
ranking.sort(key=lambda r: (-r["macro_f1"], -r["auc"]))
for name, values in (("ranking", ranking), ("paired_metrics", rows), ("per_seed", each)):
    with (destination / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
for row in ranking[:10]:
    print(row)

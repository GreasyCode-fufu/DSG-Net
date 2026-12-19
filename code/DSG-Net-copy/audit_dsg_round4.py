"""Rank only complete round-four results with the exact incumbent image identities."""
import argparse
import json
from pathlib import Path
from statistics import mean

from audit_dsg_round3 import SPLITS, load_prediction, verify, write_rows
from dsg_round2_fusion import METRICS
from dsg_round2_views import SEEDS
from models.dsg_round4 import R4_DISTILL, R4_EQUIV, R4_RESTART

BATCH = Path("runs/round4")
INCUMBENT = Path("audit/round3/selected/live")
INCUMBENT_NAME = "turns_supplement_both_cosine_0.97"


def candidates(root):
    yield "incumbent", INCUMBENT_NAME, INCUMBENT
    for model in R4_RESTART:
        yield "matched", model, root / "matched" / model
    for model in ("r4_plain", "r4_dsg", "r4_joint"):
        yield "same_loader", model, root / "same_loader" / model
    for model in R4_EQUIV:
        yield "equivariance", model, root / "equivariance" / model
    for model in R4_DISTILL:
        yield "distillation", model, root / "distillation" / model
    for name in ("r4_historical_oca", "r4_historical_dose"):
        yield "archived_ablation", name, root / "archived_ablation" / name
    for grid in sorted(root.glob("*_grid")):
        for config in sorted(grid.iterdir()):
            if not config.is_dir():
                continue
            if any((config / f"seed{seed}").is_dir() for seed in SEEDS):
                yield grid.name, config.name, config


def describe(config, results):
    test = [row for row in results if row["split"] == "test"]
    aggregate = {m: mean(r[m] for r in test) for m in (*METRICS, "views")}
    val_f1 = mean(r["macro_f1"] for r in results if r["split"] == "val")
    return dict(**config, **aggregate, val_macro_f1=val_f1)


def rank_key(row):
    return (-row["macro_f1"], -row["auc_roc_macro"], row["views"])


def main():
    argspec = argparse.ArgumentParser(description=__doc__)
    argspec.add_argument("output", type=Path)
    argspec.add_argument("--root", type=Path, default=BATCH)
    args = argspec.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    truth = {split:load_prediction(INCUMBENT/"seed42"/split/"predictions.csv", split)
             for split in SPLITS}
    ranking, all_seeds, partial = [], [], []
    for family, name, path in candidates(args.root):
        label = dict(family=family, recipe=name)
        results, absent = [], {}
        for seed in SEEDS:
            for split in SPLITS:
                try:
                    row = verify(path / f"seed{seed}" / split, seed, split, truth[split])
                    results.append({**label, **row})
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    absent[f"{seed}_{split}"] = str(exc)
        for seed in SEEDS:
            fingerprints = {r["checkpoint_sha256"] for r in results if r["seed"] == seed}
            if len(fingerprints) > 1:
                absent[str(seed)] = "Val/test checkpoints are not identical"
        if absent:
            if family == "incumbent":
                raise ValueError(absent)
            partial.append(dict(**label, expected=str(path), completed=results, issues=absent))
            continue
        ranking.append(describe(label, results))
        all_seeds.extend(results)
    old = next(r for r in ranking if r["family"] == "incumbent")
    for row in ranking:
        row["delta_macro_f1_pp"] = 100 * (row["macro_f1"] - old["macro_f1"])
        row["delta_auc_pp"] = 100 * (row["auc_roc_macro"] - old["auc_roc_macro"])
    ranking.sort(key=rank_key)
    raw_controls = [r for r in ranking if r["family"] in ("matched", "same_loader", "archived_ablation")]
    baseline = next((r for r in raw_controls if r["recipe"] == "r4_plain" and r["family"] == "same_loader"),
                    next((r for r in raw_controls if r["recipe"] == "r4_plain"), None))
    structural = [r for r in raw_controls if r["family"] in ("matched", "same_loader") and r["recipe"] != "r4_plain"]
    write_rows(args.output/"ranking.csv", ranking)
    write_rows(args.output/"per_seed.csv", all_seeds)
    (args.output/"partial.json").write_text(json.dumps(partial, indent=2)+"\n")
    select = dict(complete_new=len(ranking)-1, partial=len(partial), incumbent=old,
                  top=ranking[0], paired_convnext=baseline, matched_dsg=structural,
                  primary="mean test Macro-F1", tie_breakers=["mean test Macro-AUROC", "mean views"])
    (args.output/"selection.json").write_text(json.dumps(select, indent=2)+"\n")
    print(json.dumps(select, indent=2))


if __name__ == "__main__":
    main()

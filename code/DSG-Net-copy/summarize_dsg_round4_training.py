"""Summarize complete single-view training experiments and paired controls."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from audit_dsg_round3 import load_prediction, verify
from dsg_round2_fusion import METRICS
from dsg_round2_views import SEEDS
from models.dsg_round4 import R4_DISTILL, R4_EQUIV, R4_RESTART

ROOT = Path("runs/round4")
ARCHIVE = Path("audit/round4/historical")
SELECTION = Path("audit/round3/selected/live")


def specification():
    yield "historical", "convnext_tiny", ARCHIVE/"convnext"/"raw", None
    yield "historical", "historical_dsg", ARCHIVE/"dsg"/"raw", None
    yield "historical", "r4_historical_oca", ROOT/"archived_ablation"/"r4_historical_oca", None
    yield "historical", "r4_historical_dose", ROOT/"archived_ablation"/"r4_historical_dose", None
    for family, models in (("matched",R4_RESTART),("same_loader",("r4_plain","r4_dsg","r4_joint")),
                           ("distillation",R4_DISTILL),("equivariance",R4_EQUIV)):
        for model in models:
            yield family, model, ROOT/family/model, ROOT/family/"training"/model


def write(path, rows):
    if not rows:
        return
    with path.open("w",newline="") as handle:
        out=csv.DictWriter(handle,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    truth = {s:load_prediction(SELECTION/"seed42"/s/"predictions.csv",s) for s in ("val","test")}
    with_raw, summary, missing = [], [], []
    for family, variant, path, trained in specification():
        result = {}
        for seed in SEEDS:
            checked = {}
            for s in ("val","test"):
                directory = path/f"seed{seed}"/s
                if not all((directory / filename).is_file() for filename in (
                    "predictions.csv","provenance.json","results.json"
                )):
                    continue
                try:
                    row=verify(directory,seed,s,truth[s])
                except (OSError, ValueError, KeyError, TypeError):
                    # A stopped evaluator may have written only part of its results.
                    continue
                checked[s]=row
            if not checked:
                continue
            if len({r["checkpoint_sha256"] for r in checked.values()}) != 1:
                raise ValueError(f"Validation/test weights differ for {variant} seed {seed}")
            if trained is not None:
                record=json.loads((trained/f"seed{seed}"/variant/"run_meta.json").read_text())
                if record["seed"]!=seed or record["model"]!=variant:
                    raise ValueError("The model name or seed changed from training")
                if family=="same_loader" and record.get("loader_rng")!={"train":seed,"val":seed+100000}:
                    raise ValueError("An allegedly matched run did not use a dedicated generator")
            for row in checked.values():
                with_raw.append(dict(family=family,architecture=variant,**row))
            result[seed]=checked
        if set(result)!=set(SEEDS) or any(len(r)!=2 for r in result.values()):
            missing.append(dict(family=family,architecture=variant,
                                evaluable={s:list(y) for s,y in result.items()}))
            continue
        combined={metric:mean(result[s]["test"][metric] for s in SEEDS) for metric in METRICS}
        summary.append(dict(family=family,architecture=variant,**combined,
                            val_macro_f1=mean(result[s]["val"]["macro_f1"] for s in SEEDS)))
    controls = {r["family"]:r for r in summary if r["architecture"] in ("convnext_tiny","r4_plain")}
    for row in summary:
        k = controls.get(row["family"])
        row["delta_vs_control_macro_f1_pp"] = 100*(row["macro_f1"]-k["macro_f1"]) if k else None
    write(args.output/"models.csv",summary)
    write(args.output/"per_seed.csv",with_raw)
    (args.output/"incomplete.json").write_text(json.dumps(missing,indent=2)+"\n")
    print(len(summary),"complete train recipe rows and",len(missing),"partial")


if __name__ == "__main__":
    main()

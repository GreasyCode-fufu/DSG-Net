"""Select a single weight interpolation for each seed using validation only."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from audit_dsg_round3 import load_prediction, verify
from dsg_round2_fusion import METRICS, write_ranking
from dsg_round2_views import CLASSES, SEEDS

ROOT = Path("runs/round4")
VALIDATION = Path("audit/round3/selected/live/seed42/val/predictions.csv")


def validation_scores(path):
    result = json.loads((path/"results.json").read_text())
    with (path/"predictions.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    target = np.array([float(r["prob_"+r["true_label"]]) for r in rows])
    loss = -np.log(target.clip(1e-12))
    categories = np.array([CLASSES.index(r["true_label"]) for r in rows])
    balanced = np.mean([loss[categories==k].mean() for k in range(3)])
    return dict(f1=result["macro_f1"], nll=float(loss.mean()), balanced_nll=float(balanced))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    targets = dict(val=load_prediction(VALIDATION,"val"),
                   test=load_prediction(VALIDATION.parent.parent/"test"/"predictions.csv","test"))
    rows=[]
    for k in (42,54,108):
        sources = [ROOT/f"wider_blend{weight}_grid"/f"raw_{k}_radius0_balance0.5" for weight in (35,65)]
        for seed in SEEDS:
            candidates = [x/f"seed{seed}" for x in sources]
            seen = [validation_scores(x/"val") for x in candidates]
            for index,path in enumerate(candidates):
                verify(path/"val",seed,"val",targets["val"])
            for field, sign in (("f1",-1),("nll",1),("balanced_nll",1)):
                spec = f"val_{field}_k{k}"
                origin = min(range(len(candidates)),key=lambda i: (sign*seen[i][field],seen[i]["nll"]))
                selected = candidates[origin]
                for split in ("val","test"):
                    directory = selected/split
                    verify(directory,seed,split,targets[split])
                    destination = args.output/spec/f"seed{seed}"/split
                    shutil.copytree(directory,destination)
                    metadata = json.loads((destination/"provenance.json").read_text())
                    metadata["selection"] = dict(objective=field,validation_scores=seen,
                                                 candidates=[str(c) for c in candidates],
                                                 selected_source=str(selected))
                    (destination/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
                    stats = json.loads((destination/"results.json").read_text())
                    rows.append(dict(recipe=spec,seed=seed,split=split,**{m:stats[m] for m in METRICS},views=1.))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

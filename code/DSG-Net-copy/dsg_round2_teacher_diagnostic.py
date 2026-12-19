"""Measure whether the same-seed CLE teacher corrects different errors than DSG."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight
from dsg_round2_views import SEEDS

SOURCE = "local_memory_grid/mean_lesion_adaptive_36"


@dataclass(frozen=True)
class Diagnostic:
    mode: str
    threshold: float


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows,overlap=[],[]
    for seed in SEEDS:
        root=args.bank_root
        dsg={s:read_bank(root/"original",seed,s) for s in ("val","test")}
        teacher={s:read_bank(root/"cle_teacher",seed,s) for s in dsg}
        base={s:read_probabilities(root/SOURCE,seed,s,bank) for s,bank in dsg.items()}
        p={}
        for s,t in teacher.items():
            if ([Path(x).resolve() for x in dsg[s]["paths"]] != [Path(x).resolve() for x in t["paths"]] or
                    not np.array_equal(dsg[s]["labels"],t["labels"])):
                raise ValueError("CLE and DSG evaluation samples differ")
            p[s]=t["probabilities"]/t["probabilities"].sum(1,keepdims=True)
        right = base["test"].argmax(1)==dsg["test"]["labels"]
        donor = p["test"].argmax(1)==dsg["test"]["labels"]
        overlap.append(dict(seed=seed,dsg_only=int((right & ~donor).sum()),
                            cle_only=int((~right & donor).sum()),both_right=int((right & donor).sum()),
                            both_wrong=int((~right & ~donor).sum())))
        for recipe in (Diagnostic(mode,threshold) for mode in ("mean","log","subtype")
                       for threshold in (0.98,0.995,1.01)):
            name=f"cle_option_{recipe.mode}_{recipe.threshold}"
            alpha=fit_weight(base["val"],p["val"],dsg["val"]["labels"],recipe)
            for s,bank in dsg.items():
                recipe_values=corrected(base[s],p[s],alpha,recipe)
                dsg_cost=json.loads((root/SOURCE/f"seed{seed}"/s/"results.json").read_text())["mean_views_per_image"]
                donor_cost=4*float((base[s].max(1)<recipe.threshold).mean())
                params=dict(alpha=alpha,diagnostic_only=True,teacher_sha256=teacher[s]["metadata"]["checkpoint_sha256"])
                result=save_case(args.output/name/f"seed{seed}"/s,bank,recipe_values,recipe,params,dsg_cost+donor_cost)
                rows.append(dict(recipe=name,seed=seed,split=s,**result))
    (args.output/"paired_overlap.json").write_text(json.dumps(overlap,indent=2)+"\n")
    write_ranking(args.output,rows)
    print("Mean oracle accuracy from either correct",mean((576-x["both_wrong"])/576 for x in overlap))


if __name__ == "__main__":
    main()

"""Compare validation-regularized consensus of different OCA readouts."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_memory_gate import odds
from dsg_round2_views import SEEDS

INPUTS={
    "anchor":"multiview_grid/weighted_views_36_fixed",
    "raw":"memory_gate_grid/overall_0.995_adaptive",
    "fine":"prototype_grid/subtype_16_11_sqrt_support_subtype",
    "layers":"layer_grid/similarity_shallow25_21_adaptive",
    "covariance":"bilinear_memory_grid/correlation_0.12_36_adaptive",
}


@dataclass(frozen=True)
class Consensus:
    members: tuple
    mode: str
    threshold: float


def combine(outputs,w,recipe):
    anchor=outputs[0]
    mask=anchor.max(1)<recipe.threshold
    p=anchor.copy()
    if recipe.mode=="mean":
        p[mask]=np.einsum("vnc,v->nc",outputs[:,mask],w)
    else:
        margins=np.stack([odds(view[mask]) for view in outputs])
        q=expit(w@margins)
        lesion=anchor[mask,:2].sum(1)
        p[mask]=np.column_stack((lesion*(1-q),lesion*q,anchor[mask,2]))
    return p


def fit(outputs,labels,recipe):
    size=len(outputs)
    prior=np.array([0.75]+[0.25/(size-1)]*(size-1))
    select=outputs[0].max(1)<recipe.threshold
    index=np.flatnonzero(select),labels[select]

    def loss(w):
        p=combine(outputs,w,recipe)[index]
        return -np.log(p.clip(1e-12)).mean()+0.30*np.square(w-prior).sum()

    result=minimize(loss,prior,method="SLSQP",bounds=[(0.6,1.)]+[(0.,0.4)]*(size-1),
                    constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-11})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        banks={s:read_bank(args.bank_root/"original",seed,s) for s in ("val","test")}
        outputs={s:{key:read_probabilities(args.bank_root/path,seed,s,bank) for key,path in INPUTS.items()}
                 for s,bank in banks.items()}
        candidates=[("anchor",key) for key in INPUTS if key!="anchor"]+[tuple(INPUTS)]
        for members in candidates:
            inputs={s:np.stack([o[key] for key in members]) for s,o in outputs.items()}
            for mode in ("mean","subtype"):
                for threshold in (0.985,0.995,1.01):
                    recipe=Consensus(members,mode,threshold)
                    label=f"{'_'.join(members)}_{mode}_{threshold}"
                    weights=fit(inputs["val"],banks["val"]["labels"],recipe)
                    for s,bank in banks.items():
                        result=combine(inputs[s],weights,recipe)
                        main=args.bank_root/INPUTS["anchor"]/f"seed{seed}"/s/"results.json"
                        cost=json.loads(main.read_text())["mean_views_per_image"]
                        score=save_case(args.output/label/f"seed{seed}"/s,bank,result,recipe,
                                        dict(weights=weights.tolist(),source_cases={k:INPUTS[k] for k in members}),cost)
                        rows.append(dict(recipe=label,seed=seed,split=s,**score))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

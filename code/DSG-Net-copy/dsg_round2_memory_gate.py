"""Fit case-dependent memory trust and compare absolute versus lesion-conditional uncertainty."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import LocalMemory, local_votes
from dsg_round2_memory import source_probabilities, standardized
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Gate:
    kind: str
    threshold: float
    trust: str
    neighbors: int = 36


def odds(x):
    return np.log(x[:,1].clip(1e-12)/x[:,0].clip(1e-12))


def eligible(p, neighbor, recipe):
    conditional=expit(odds(p))
    confidence=np.maximum(conditional,1-conditional)
    if recipe.kind=="overall":
        return p.max(1)<recipe.threshold
    if recipe.kind=="conditional":
        return (confidence<recipe.threshold)&(p[:,2]<0.7)
    local=expit(odds(neighbor))
    disagreement=(conditional>0.5)!=(local>0.5)
    return (confidence<recipe.threshold)&(p[:,2]<0.7)&disagreement


def apply(p, neighbor, fitted, recipe):
    selected=eligible(p,neighbor,recipe)
    original=p[selected]
    reference=neighbor[selected]
    alpha=fitted[0]
    reliability=2*np.abs(expit(odds(reference))-0.5)
    if recipe.trust=="adaptive":
        alpha=alpha*(0.35+0.65*reliability)
    elif recipe.trust=="two_stage":
        alpha=(1-reliability)*alpha+reliability*fitted[1]
    adjustment=expit((1-alpha)*odds(original)+alpha*odds(reference))
    lesion=original[:,:2].sum(1)
    result=p.copy()
    result[selected]=np.column_stack((lesion*(1-adjustment),lesion*adjustment,original[:,2]))
    return result, selected


def fit(p, neighbor, labels, recipe):
    selected=eligible(p,neighbor,recipe)
    if not selected.any():
        return np.zeros(2)
    group=np.arange(len(labels))[selected],labels[selected]
    two=recipe.trust=="two_stage"
    bounds=[(0.,0.65), (0.,0.65) if two else (0.,0.)]

    def objective(parameters):
        score,_=apply(p,neighbor,parameters,recipe)
        regularizer=0.12*parameters[0]**2
        if two:
            regularizer+=0.12*(parameters[1]-parameters[0])**2
        return -np.log(score[group].clip(1e-12)).mean()+regularizer

    output=minimize(objective,[0.1,0.1 if two else 0.],bounds=bounds,method="L-BFGS-B")
    if not output.success:
        raise ValueError(output.message)
    return output.x


def cases():
    for kind in ("overall","conditional","disagreement"):
        for threshold in (0.98,0.995,0.999,1.01):
            for trust in ("fixed","adaptive","two_stage"):
                yield f"{kind}_{threshold}_{trust}", Gate(kind,threshold,trust)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    archive={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"embedding",seed,"train")
        embeddings={s:read_bank(root/"embedding",seed,s) for s in ("val","test")}
        views={s:read_bank(root/"original",seed,s) for s in embeddings}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*embeddings.values(),*views.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Weight mismatch")
        base={s:source_probabilities(b,archive[seed])["round1"] for s,b in views.items()}
        neighbors={}
        reference=feature_bank(train,"mean")
        for s,q in embeddings.items():
            if not np.array_equal(q["paths"],views[s]["paths"]) or set(q["paths"]) & set(train["paths"]):
                raise ValueError("Query split mismatch")
            original, probe=standardized(reference,feature_bank(q,"mean"))
            neighbors[s]=local_votes(original,probe,train["labels"],
                                     LocalMemory("mean",36,"lesion","cosine","adaptive"))
        for name,recipe in cases():
            params=fit(base["val"][0],neighbors["val"],views["val"]["labels"],recipe)
            for s,bank in views.items():
                p,count=base[s]
                result,selected=apply(p,neighbors[s],params,recipe)
                metadata=dict(trust=params.tolist(),adjusted_fraction=float(selected.mean()),
                              train_sha256=train["sha256"])
                stats=save_case(args.output/name/f"seed{seed}"/s,bank,result,recipe,metadata,count)
                rows.append(dict(recipe=name,seed=seed,split=s,**stats))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

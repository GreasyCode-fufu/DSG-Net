"""Test calibration-parameter shrinkage while keeping checkpoints and galleries separate."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold

from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_local_memory import LocalMemory,local_votes
from dsg_round2_memory import source_probabilities,standardized
from dsg_round2_memory_gate import Gate,apply,eligible,fit
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Shrinkage:
    method: str
    strength: float
    threshold: float


def read_seed(root,seed,history):
    train=read_bank(root/"embedding",seed,"train")
    embeddings={s:read_bank(root/"embedding",seed,s) for s in ("val","test")}
    views={s:read_bank(root/"original",seed,s) for s in embeddings}
    if {b["metadata"]["checkpoint_sha256"] for b in (train,*embeddings.values(),*views.values())}!={history["checkpoint_sha256"]}:
        raise ValueError("Checkpoint mismatch")
    source=feature_bank(train,"mean")
    neighbors={}
    for s,b in embeddings.items():
        if not np.array_equal(b["paths"],views[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
            raise ValueError("Non-disjoint or unmatched gallery")
        t,x=standardized(source,feature_bank(b,"mean"))
        neighbors[s]=local_votes(t,x,train["labels"],LocalMemory("mean",36,"lesion","cosine","adaptive"))
    base={s:source_probabilities(b,history)["round1"] for s,b in views.items()}
    return views,base,neighbors,train["sha256"]


def mean_loss(alpha,seed_data,gate):
    parts=[]
    for banks,p,n,_ in seed_data.values():
        base=p["val"][0]
        chosen=eligible(base,n["val"],gate)
        recipe,_=apply(base,n["val"],[alpha,0.],gate)
        label=banks["val"]["labels"]
        parts.append(-np.log(recipe[np.flatnonzero(chosen),label[chosen]].clip(1e-12)).mean())
    return np.mean(parts)+0.12*alpha**2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    historical={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    seed_data={s:read_seed(args.bank_root,s,historical[s]) for s in SEEDS}
    rows=[]
    for threshold in (0.98,0.995,0.999):
        gate=Gate("overall",threshold,"adaptive")
        common=minimize_scalar(mean_loss,args=(seed_data,gate),bounds=(0,0.65),method="bounded")
        if not common.success:
            raise ValueError(common.message)
        for seed,(banks,base,neighbor,train_sha) in seed_data.items():
            p=base["val"][0]
            n=neighbor["val"]
            y=banks["val"]["labels"]
            individual=fit(p,n,y,gate)[0]
            folds=StratifiedKFold(5,shuffle=True,random_state=seed)
            fitted=[fit(p[i],n[i],y[i],gate)[0] for i,_ in folds.split(y,y)]
            for method,value in (("pooled",common.x),("bagged",float(np.mean(fitted))),
                                 ("median",float(np.median(fitted)))):
                for strength in (0.35,0.70,1.0):
                    selected=(1-strength)*individual+strength*value
                    recipe=Shrinkage(method,strength,threshold)
                    name=f"{method}_{strength}_{threshold}"
                    for split,bank in banks.items():
                        raw,count=base[split]
                        scores,_=apply(raw,neighbor[split],[selected,0.],gate)
                        params=dict(alpha=float(selected),individual=float(individual),prior=float(value),
                                    train_sha256=train_sha)
                        result=save_case(args.output/name/f"seed{seed}"/split,bank,scores,recipe,params,count)
                        rows.append(dict(recipe=name,seed=seed,split=split,**result))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

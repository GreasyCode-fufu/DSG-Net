"""Evaluate a cheap two-stage policy that reuses the features of the actual views."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION,apply_subtype,fit_subtype,ordered,read_bank,save_case,write_ranking
from dsg_round2_local_memory import LocalMemory,local_votes
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate,apply,fit
from dsg_round2_multiview_memory import gallery,tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Cascade:
    confidence: float
    confirm: float
    calibrate: str
    trust: str


def first_and_second(probabilities,features,weights,recipe):
    base=probabilities[:,0].copy()
    description=features[:,0].copy()
    first=base.max(1)<recipe.confidence
    weight=weights[[0,3]]
    weight=weight/weight.sum()
    p=np.einsum("nvk,v->nk",probabilities[first][:,[0,3]],weight)
    z=np.einsum("nvk,v->nk",features[first][:,[0,3]],weight)
    strong=(probabilities[first,0].argmax(1)==probabilities[first,3].argmax(1)) & (p.max(1)>=recipe.confirm)
    more=~strong
    if more.any():
        p[more]=np.einsum("nvc,v->nc",probabilities[first][more],weights)
        z[more]=np.einsum("nvc,v->nc",features[first][more],weights)
    base[first]=p
    description[first]=z
    return base,description,float(1+first.mean()+2*more.sum()/len(base))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    historical={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"multiview_embeddings",seed,"train")
        query={s:read_bank(root/"multiview_embeddings",seed,s) for s in ("val","test")}
        banks={s:read_bank(root/"original",seed,s) for s in query}
        history=historical[seed]
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*query.values(),*banks.values())}!={
            history["checkpoint_sha256"]
        }:
            raise ValueError("Mismatched feature checkpoint")
        for s,b in banks.items():
            if not np.array_equal(b["paths"],query[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
                raise ValueError("Mismatched query or gallery")
        probability={s:softmax(ordered(b,ROTATION),axis=2) for s,b in banks.items()}
        weights=np.array(history["view_weights"])
        reference=gallery(tensors(train),"weighted",weights)
        for conf in (0.98,0.995):
            for more in (0.87,0.9,0.93):
                raw={s:first_and_second(probability[s],tensors(b),weights,Cascade(conf,more,"original","fixed"))
                     for s,b in query.items()}
                local={s:local_votes(*standardized(reference,x[1]),train["labels"],
                                     LocalMemory("mean",36,"lesion","cosine","adaptive")) for s,x in raw.items()}
                labels=banks["val"]["labels"]
                for mode in ("original","refit"):
                    subtype=history["subtype_parameters"] if mode=="original" else fit_subtype(raw["val"][0],labels).tolist()
                    base={s:apply_subtype(x[0],subtype) for s,x in raw.items()}
                    for trust in ("fixed","adaptive"):
                        recipe=Cascade(conf,more,mode,trust)
                        name=f"cascade_{conf}_{more}_{mode}_{trust}"
                        gate=Gate("overall",0.995,trust)
                        alpha=fit(base["val"],local["val"],labels,gate)
                        for s,bank in banks.items():
                            candidate,_=apply(base[s],local[s],alpha,gate)
                            params=dict(trust=alpha.tolist(),subtype=subtype,train_sha256=train["sha256"],
                                        view_weights=weights.tolist())
                            result=save_case(args.output/name/f"seed{seed}"/s,bank,candidate,recipe,params,raw[s][2])
                            rows.append(dict(recipe=name,seed=seed,split=s,**result))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Compare shallow and middle OCA gallery evidence under one set of DSG logits."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities,standardized
from dsg_round2_memory_gate import Gate,apply,fit
from dsg_round2_views import SEEDS

WEIGHTS={
    "shallow":(1.,0.,0.), "middle":(0.,1.,0.),
    "shallow25":(0.25,0.75,0.),
    "shallow50":(0.5,0.5,0.),
    "middle_deep":(0.,0.7,0.3),
    "triple":(0.25,0.55,0.2),
}


@dataclass(frozen=True)
class LayerMix:
    method: str
    mixture: str
    neighbors: int
    trust: str
    bandwidth: str="adaptive"


def features(bank,stage):
    x=bank[stage]
    return x[:,:x.shape[1]//2] if stage in ("shallow","middle") else x


def scores(train,query,lesion):
    values=[]
    for stage in ("shallow","middle","deep"):
        t,q=standardized(features(train,stage),features(query,stage))
        values.append(q@t[lesion].T)
    return np.stack(values)


def fused(values,labels,recipe):
    if recipe.method=="similarity":
        mixture=WEIGHTS[recipe.mixture]
        score=np.einsum("l,lij->ij",mixture,values)
        return votes_from_similarity(score,labels,recipe)
    branches=np.stack([votes_from_similarity(x,labels,recipe) for x in values])
    binary=branches[:,:,1]/(branches[:,:,0]+branches[:,:,1])
    weight=(0.3+np.abs(2*binary-1)) * np.asarray(WEIGHTS[recipe.mixture])[:,None]
    weight/=weight.sum(0,keepdims=True)
    return np.einsum("li,lic->ic",weight,branches)


def cases():
    for method in ("similarity","confidence"):
        for mixture in WEIGHTS:
            if method=="confidence" and mixture in ("shallow","middle"):
                continue
            for k in (21,36):
                for trust in ("fixed","adaptive"):
                    yield f"{method}_{mixture}_{k}_{trust}",LayerMix(method,mixture,k,trust)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    prior={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"layer_embeddings",seed,"train")
        emb={s:read_bank(root/"layer_embeddings",seed,s) for s in ("val","test")}
        views={s:read_bank(root/"original",seed,s) for s in emb}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*emb.values(),*views.values())}!={prior[seed]["checkpoint_sha256"]}:
            raise ValueError("Layer/gallery checkpoint mismatch")
        for s,b in views.items():
            if not np.array_equal(b["paths"],emb[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
                raise ValueError("Query samples and train gallery must be disjoint")
        p={s:source_probabilities(b,prior[seed])["round1"] for s,b in views.items()}
        lesion=train["labels"]<2
        similarities={s:scores(train,q,lesion) for s,q in emb.items()}
        observed={}
        for name,recipe in cases():
            key=(recipe.method,recipe.mixture,recipe.neighbors)
            if key not in observed:
                observed[key]={s:fused(d,train["labels"][lesion],recipe) for s,d in similarities.items()}
            votes=observed[key]
            gate=Gate("overall",0.995,recipe.trust)
            alpha=fit(p["val"][0],votes["val"],views["val"]["labels"],gate)
            for s,bank in views.items():
                base,views_count=p[s]
                result,_=apply(base,votes[s],alpha,gate)
                meta=dict(trust=alpha.tolist(),train_sha256=train["sha256"])
                stat=save_case(args.output/name/f"seed{seed}"/s,bank,result,recipe,meta,views_count)
                rows.append(dict(recipe=name,seed=seed,split=s,**stat))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Learn one-pass OCA trust from agreement between neighborhood scales."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from dsg_round2_fusion import ordered, save_case, write_ranking
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit, odds
from dsg_round2_views import SEEDS
from dsg_round4_extended_gallery import ExtendedGallery, neighborhood, vote
from dsg_round4_paired_policy import pool, read_inputs


@dataclass(frozen=True)
class ScaleConsensus:
    scales: tuple
    threshold: float
    weighting: str
    trust: str


def combine(parts, recipe):
    subset = np.stack([odds(parts[k]) for k in recipe.scales])
    if recipe.weighting == "median":
        response = np.median(subset,axis=0)
    else:
        response = np.average(subset,axis=0,weights=(0.2,0.6,0.2))
        if recipe.weighting == "consistency":
            response *= np.exp(-0.18 * subset.std(0))
    q = expit(response)
    return np.column_stack((1-q,q,np.zeros(len(q))))


def choices():
    for values in ((24,42,54),(36,42,72),(24,54,90),(36,54,108)):
        tag = "_".join(map(str,values))
        for edge in (0.99,0.995,0.999):
            for mode in ("weighted","median","consistency"):
                for trust in ("fixed","two_stage"):
                    yield f"s{tag}_{edge:g}_{mode}_{trust}", ScaleConsensus(values,edge,mode,trust)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        train,banks,_=read_inputs(args.bank/"train",args.bank/"eval",args.bank/"eval",seed)
        gallery=pool(train,("raw",))[:,0]
        keep=train["labels"]<2
        labels=train["labels"][keep]
        base={s:softmax(ordered(b,("raw",))[:,0],axis=1) for s,b in banks.items()}
        votes={}
        for s,b in banks.items():
            lib,query=standardized(gallery,pool(b,("raw",))[:,0])
            similarities=query@lib[keep].T
            votes[s]={k:vote(*neighborhood(similarities,k),labels,ExtendedGallery(k,0.,0.5))
                      for k in (24,36,42,54,72,90,108)}
        for name,decision in choices():
            score={s:combine(p,decision) for s,p in votes.items()}
            gate=Gate("overall",decision.threshold,decision.trust)
            alpha=fit(base["val"],score["val"],banks["val"]["labels"],gate)
            for s,b in banks.items():
                result=apply(base[s],score[s],alpha,gate)[0]
                metadata=dict(trust=alpha.tolist(),train_sha256=train["sha256"])
                stats=save_case(args.output/name/f"seed{seed}"/s,b,result,decision,metadata,1.)
                rows.append(dict(recipe=name,seed=seed,split=s,**stats))
        print("PASS neighborhood consensus",seed,flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

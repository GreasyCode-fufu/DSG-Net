"""Use a query-specific, regularized two-class OCA discriminant in the train gallery."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax

from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_local_memory import embedding_arrays
from dsg_round2_memory import source_probabilities
from dsg_round2_memory_gate import Gate,apply,fit
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class LocalDiscriminant:
    size: int
    covariance: str
    prior: str
    trust: str


def neighborhoods(train,query,labels,k):
    space=query@train.T
    result=[]
    for target in (0,1):
        available=labels==target
        score=space[:,available]
        nearest=np.argpartition(-score,k-1,axis=1)[:,:k]
        points=train[available][nearest]
        confidence=softmax(np.take_along_axis(score,nearest,axis=1)/0.035,axis=1)
        center=np.einsum("nk,nkd->nd",confidence,points)
        difference=points-center[:,None]
        cov=np.einsum("nk,nki,nkj->nij",confidence,difference,difference)
        result.append((center,cov))
    sample=np.argpartition(-space,35,axis=1)[:,:36]
    weights=softmax(np.take_along_axis(space,sample,axis=1)/0.035,axis=1)
    prior=(weights*(labels[sample]==1)).sum(1).clip(0.02,0.98)
    return result, np.log(prior/(1-prior))


def local_scores(neighborhood, query, covariance, prior):
    (negative,cn),(positive,cp)=neighborhood[0]
    difference=positive-negative
    q=query-(positive+negative)*0.5
    pooled=(cn+cp)*0.5
    diagonal=pooled.diagonal(axis1=1,axis2=2)
    if covariance=="isotropic":
        projected=difference/(0.04+diagonal.mean(1,keepdims=True))
    elif covariance=="diagonal":
        projected=difference/(0.03+diagonal)
    else:
        shrunk=0.5*pooled
        index=np.arange(shrunk.shape[-1])
        shrunk[:,index,index]+=0.5*diagonal+0.02
        projected=np.linalg.solve(shrunk,difference[...,None])[:,:,0]
    raw=(q*projected).sum(1)
    if prior=="local":
        raw=raw+0.35*neighborhood[1]
    return raw


def calibrate(scores,labels):
    use=labels<2
    x=scores[use]
    y=labels[use]==1

    def objective(coeffs):
        slope, intercept=coeffs
        logits=slope*x+intercept
        return (np.logaddexp(0,logits)-y*logits).mean()+0.08*(slope-1.)**2+0.08*intercept**2

    f=minimize(objective,[1.,0.],bounds=((0.15,4.),(-0.5,0.5)),method="L-BFGS-B")
    if not f.success:
        raise ValueError(f.message)
    return f.x


def configs():
    for k in (12,24,36):
        for covariance in ("isotropic","diagonal","regularized"):
            for prior in ("uniform","local"):
                for trust in ("fixed","adaptive"):
                    yield f"lda_{k}_{covariance}_{prior}_{trust}",LocalDiscriminant(k,covariance,prior,trust)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    saved={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"embedding",seed,"train")
        banks={s:read_bank(root/"embedding",seed,s) for s in ("val","test")}
        view={s:read_bank(root/"original",seed,s) for s in banks}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*banks.values(),*view.values())}!={
            saved[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Different checkpoints for local learning")
        for s,b in banks.items():
            if not np.array_equal(b["paths"],view[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
                raise ValueError("Invalid split for local discrimination")
        vectors=embedding_arrays(train,banks,"mean","pca",seed)
        in_lesion=train["labels"]<2
        base={s:source_probabilities(bank,saved[seed])["round1"] for s,bank in view.items()}
        support={}
        posterior={}
        for name,recipe in configs():
            if recipe.size not in support:
                support[recipe.size]={s:neighborhoods(a[in_lesion],b,train["labels"][in_lesion],recipe.size)
                                      for s,(a,b) in vectors.items()}
            key=recipe.size,recipe.covariance,recipe.prior
            if key not in posterior:
                z={s:local_scores(support[recipe.size][s],b,recipe.covariance,recipe.prior)
                   for s,(_,b) in vectors.items()}
                calibrator=calibrate(z["val"],view["val"]["labels"])
                p={s:expit(calibrator[0]*x+calibrator[1]).clip(1e-6,1-1e-6) for s,x in z.items()}
                posterior[key]=calibrator,{s:np.column_stack((1.-x,x,np.zeros(len(x)))) for s,x in p.items()}
            calibrator,reference=posterior[key]
            gate=Gate("overall",0.995,recipe.trust)
            trust=fit(base["val"][0],reference["val"],view["val"]["labels"],gate)
            for s,bank in view.items():
                raw,count=base[s]
                result,_=apply(raw,reference[s],trust,gate)
                meta=dict(trust=trust.tolist(),calibrator=calibrator.tolist(),train_sha256=train["sha256"])
                metric=save_case(args.output/name/f"seed{seed}"/s,bank,result,recipe,meta,count)
                rows.append(dict(recipe=name,seed=seed,split=s,**metric))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

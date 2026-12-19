"""Choose an input-dependent OCA neighborhood and discount unstable view evidence."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,softmax

from dsg_round2_fusion import ordered,read_bank,save_case,write_ranking
from dsg_round2_memory import source_probabilities,unit_rows
from dsg_round2_memory_gate import odds
from dsg_round2_multiview_memory import gallery,query,tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Gallery:
    radius: float
    kernel: str
    use_stability: bool


def vote(scores,labels,recipe):
    # Select at most 60 distinct images and retain at least 12 within the similarity neighborhood.
    idx=np.argpartition(-scores,59,axis=1)[:,:60]
    score=np.take_along_axis(scores,idx,axis=1)
    order=np.argsort(-score,axis=1)
    idx=np.take_along_axis(idx,order,axis=1)
    score=np.take_along_axis(score,order,axis=1)
    gap=score[:,:1]-score
    if recipe.radius==0.:
        size=np.full(len(score),36)
    else:
        size=np.clip((gap<=recipe.radius).sum(1),12,60)
    retained=np.arange(60)<size[:,None]
    spread=np.take_along_axis(gap,(size-1)[:,None],axis=1)
    if recipe.kernel=="local":
        breadth=np.clip(spread*0.5,0.012,0.08)
    else:
        breadth=0.035
    attention=softmax(np.where(retained,-gap/breadth,-np.inf),axis=1)
    attention/=np.sqrt(np.bincount(labels)[labels[idx]])
    malignant=(attention*(labels[idx]==1)).sum(1)/attention.sum(1)
    return 0.98*malignant+0.01,size


def embed(raw,center,scale):
    shape=raw.shape
    return unit_rows(((raw-center)/scale).reshape(-1,shape[-1])).reshape(shape)


def update(p,local,alpha,agreement):
    selected=p.max(1)<0.995
    old=p[selected]
    weight=alpha*agreement[selected]
    ref=local[selected]
    ratio=(1-weight)*odds(old)+weight*np.log(ref/(1-ref))
    malignant=expit(ratio)
    lesion=old[:,:2].sum(1)
    p=p.copy()
    p[selected]=np.column_stack((lesion*(1-malignant),lesion*malignant,old[:,2]))
    return p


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
        train=read_bank(root/"multiview_embeddings",seed,"train")
        banks={s:read_bank(root/"multiview_embeddings",seed,s) for s in ("val","test")}
        views={s:read_bank(root/"original",seed,s) for s in banks}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*banks.values(),*views.values())}!={prior[seed]["checkpoint_sha256"]}:
            raise ValueError("Incompatible train gallery and queries")
        for s,b in banks.items():
            if not np.array_equal(b["paths"],views[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
                raise ValueError("Mismatch of sample identities")
        weights=np.array(prior[seed]["view_weights"])
        ref=gallery(tensors(train),"weighted",weights)
        center,scale=ref.mean(0),np.sqrt(ref.std(0).clip(0.02))
        lesion=train["labels"]<2
        table=embed(ref,center,scale)[lesion]
        labels=train["labels"][lesion]
        anchor={s:source_probabilities(b,prior[seed])["round1"] for s,b in views.items()}
        similarities={}
        separate={}
        scheduled={}
        for s,b in banks.items():
            x=tensors(b)
            q=query(x,"views",weights,views[s])
            similarities[s]=embed(q,center,scale)@table.T
            separate[s]=embed(x,center,scale)@table.T
            scheduled[s]=softmax(ordered(views[s],("raw",))[:,0],axis=1).max(1)<0.995
        for radius in (0.,0.025,0.045,0.070,0.10):
            for kernel in ("fixed","local"):
                for use in (False,True):
                    spec=Gallery(radius,kernel,use)
                    key=f"radius_{radius}_{kernel}_{'stable' if use else 'uniform'}"
                    votes={}
                    for s,x in similarities.items():
                        p,k=vote(x,labels,spec)
                        stability=np.ones(len(p))
                        idx=scheduled[s]
                        if use and idx.any():
                            cube=separate[s][idx]
                            n=vote(cube.reshape(-1,cube.shape[-1]),labels,spec)[0].reshape(-1,4)
                            dispersion=np.sum(weights*(n-(n*weights).sum(1,keepdims=True))**2,axis=1)
                            stability[idx]=np.exp(-4*dispersion)
                        votes[s]=(p,k,stability)
                    base=anchor["val"][0]
                    y=views["val"]["labels"]
                    mask=base.max(1)<0.995
                    local,_,agreement=votes["val"]

                    def objective(alpha):
                        out=update(base,local,alpha,agreement)
                        return -np.log(out[np.flatnonzero(mask),y[mask]].clip(1e-12)).mean()+0.12*alpha**2

                    result=minimize_scalar(objective,bounds=(0.,0.65),method="bounded")
                    if not result.success:
                        raise ValueError(result.message)
                    for s,bank in views.items():
                        base,count=anchor[s]
                        local,k,agreement=votes[s]
                        p=update(base,local,float(result.x),agreement)
                        meta=dict(alpha=float(result.x),neighbors_mean=float(k.mean()),
                                  train_sha256=train["sha256"],chosen_view_stability=float(agreement.mean()))
                        r=save_case(args.output/key/f"seed{seed}"/s,bank,p,spec,meta,count)
                        rows.append(dict(recipe=key,seed=seed,split=s,**r))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

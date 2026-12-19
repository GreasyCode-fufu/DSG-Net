"""Test validation-fitted gallery trust caps after a seed reaches its bound."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from dsg_round2_fusion import ordered, save_case, write_ranking
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, eligible
from dsg_round2_views import SEEDS
from dsg_round4_extended_gallery import ExtendedGallery, neighborhood, vote
from dsg_round4_paired_policy import pool, read_inputs


@dataclass(frozen=True)
class TrustLimit:
    bound: float
    penalty: float
    threshold: float
    objective: str
    neighbors: int = 42


def fit_local(base, local, labels, policy):
    spec = Gate("overall",policy.threshold,"fixed")
    mask = eligible(base, local, spec)
    if not mask.any():
        return 0.0
    selected = np.flatnonzero(mask),labels[mask]
    importance = None if policy.objective=="natural" else 1/np.sqrt(np.bincount(labels)[labels[mask]])

    def objective(weight):
        p,_=apply(base,local,(weight,0.),spec)
        nll = -np.log(p[selected].clip(1e-12))
        return np.average(nll,weights=importance)+policy.penalty * weight**2

    result=minimize_scalar(objective,bounds=(0.,policy.bound),method="bounded",
                           options={"xatol":1e-9})
    if not result.success:
        raise ValueError(result.message)
    return float(result.x)


def cases(neighbors):
    for cap in (.65,.775,.9):
        for penalty in (.075,.12,.18):
            for threshold in (.995,.998):
                for loss in ("natural","balanced"):
                    stem = f"cap{cap:g}_penalty{penalty:g}_gate{threshold:g}_{loss}"
                    for k in neighbors:
                        name = stem if k == 42 else f"{stem}_k{k}"
                        yield name,TrustLimit(cap,penalty,threshold,loss,k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--neighbors", nargs="+", type=int, default=[42])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        fit_path=args.selection/f"seed{seed}/val/provenance.json"
        source=json.loads(fit_path.read_text())
        chosen=source["checkpoint"]
        selected_weight=35 if "r2_full_decay_all_0.35" in chosen else 65
        root=Path(f"runs/round4/blend{selected_weight}_policy_grid.bank")
        train,banks,_=read_inputs(root/"train",root/"eval",root/"eval",seed)
        if train["metadata"]["checkpoint_sha256"]!=source["checkpoint_sha256"]:
            raise ValueError("Cannot reproduce selected interpolation with its train gallery")
        library=pool(train,("raw",))[:,0]
        lesion=train["labels"]<2
        labels=train["labels"][lesion]
        base={s:softmax(ordered(b,("raw",))[:,0],axis=1) for s,b in banks.items()}
        neighbors={}
        for s,b in banks.items():
            ref,query=standardized(library,pool(b,("raw",))[:,0])
            matrix = query @ ref[lesion].T
            neighbors[s] = {k:vote(*neighborhood(matrix,k),labels,ExtendedGallery(k,0.,0.5))
                            for k in args.neighbors}
        for name,policy in cases(args.neighbors):
            k = policy.neighbors
            weight=fit_local(base["val"],neighbors["val"][k],banks["val"]["labels"],policy)
            spec=Gate("overall",policy.threshold,"fixed")
            for s,b in banks.items():
                p,_=apply(base[s],neighbors[s][k],(weight,0.),spec)
                result=save_case(args.output/name/f"seed{seed}"/s,b,p,policy,
                    dict(gallery_trust=[weight,0.],train_sha256=train["sha256"],
                         interpolation_weight=selected_weight/100),1.)
                rows.append(dict(recipe=name,seed=seed,split=s,**result))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

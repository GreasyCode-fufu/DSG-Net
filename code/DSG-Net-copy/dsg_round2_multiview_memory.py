"""Test orientation-invariant galleries and queries from already scheduled views."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import (ROTATION, apply_subtype, fit_subtype, ordered,
                               read_bank, save_case, write_ranking)
from dsg_round2_local_memory import LocalMemory, local_votes
from dsg_round2_memory import source_probabilities, standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Invariant:
    gallery: str
    query: str
    neighbors: int
    trust: str
    single: bool = False
    calibrated: bool = False


def tensors(bank):
    if tuple(bank["views"])!=ROTATION:
        raise ValueError("This comparison requires the archived four-view order")
    return bank["middle"][...,:bank["middle"].shape[-1]//2]


def gallery(embeddings, method, weights):
    if method=="raw":
        return embeddings[:,0]
    if method=="equal":
        return embeddings.mean(1)
    return np.einsum("nvc,v->nc",embeddings,weights)


def query(embeddings, method, weights, original):
    anchor=embeddings[:,0]
    out=anchor.copy()
    if method=="raw":
        return out
    used=softmax(ordered(original,("raw",))[:,0],axis=1).max(1)<0.995
    mixed=np.einsum("nvc,v->nc",embeddings[used],weights)
    if method=="conservative":
        mixed=0.5*(anchor[used]+mixed)
    out[used]=mixed
    return out


def cases(single=False):
    if single:
        for library in ("raw", "equal", "weighted"):
            for k in (21,36):
                for trust in ("fixed","adaptive"):
                    for calibrated in (False,True):
                        alias=f"{library}_{k}_{trust}_{'calibrated' if calibrated else 'raw'}"
                        yield alias,Invariant(library,"raw",k,trust,True,calibrated)
        return
    for g in ("raw","equal","weighted"):
        for q in ("raw","views","conservative"):
            for k in (21,36):
                for trust in ("fixed","adaptive"):
                    yield f"{g}_{q}_{k}_{trust}",Invariant(g,q,k,trust)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    parser.add_argument("--single",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    archive={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"multiview_embeddings",seed,"train")
        banks={s:read_bank(root/"multiview_embeddings",seed,s) for s in ("val","test")}
        old={s:read_bank(root/"original",seed,s) for s in banks}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*banks.values(),*old.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Different checkpoints")
        for split,bank in banks.items():
            if not np.array_equal(bank["paths"],old[split]["paths"]) or set(bank["paths"]) & set(train["paths"]):
                raise ValueError("Different or overlapping feature and prediction samples")
        base={s:source_probabilities(bank,archive[seed]) for s,bank in old.items()}
        calibration=fit_subtype(base["val"]["single"][0],old["val"]["labels"]) if args.single else None
        weights=np.array(archive[seed]["view_weights"])
        sets={kind:gallery(tensors(train),kind,weights) for kind in ("raw","equal","weighted")}
        probes={kind:{s:query(tensors(b),kind,weights,old[s]) for s,b in banks.items()}
                for kind in ("raw","views","conservative")}
        seen={}
        for name,recipe in cases(args.single):
            baseline={}
            for s,inputs in base.items():
                p,count=inputs["single" if recipe.single else "round1"]
                baseline[s]=(apply_subtype(p,calibration) if recipe.calibrated else p,count)
            key=(recipe.gallery,recipe.query,recipe.neighbors)
            if key not in seen:
                encoded={s:standardized(sets[recipe.gallery],q) for s,q in probes[recipe.query].items()}
                seen[key]={s:local_votes(*x,train["labels"],LocalMemory(
                    "mean",recipe.neighbors,"lesion","cosine","adaptive"
                )) for s,x in encoded.items()}
            neighbor=seen[key]
            gate=Gate("overall",0.995,recipe.trust,recipe.neighbors)
            fitted=fit(baseline["val"][0],neighbor["val"],old["val"]["labels"],gate)
            for s,bank in old.items():
                p,count=baseline[s]
                probability,mask=apply(p,neighbor[s],fitted,gate)
                meta=dict(trust=fitted.tolist(),train_sha256=train["sha256"],
                          subtype=calibration.tolist() if recipe.calibrated else None,
                          query_bank_sha256=banks[s]["sha256"], adjusted_fraction=float(mask.mean()))
                metric=save_case(args.output/name/f"seed{seed}"/s,bank,probability,recipe,meta,count)
                rows.append(dict(recipe=name,seed=seed,split=s,**metric))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Use OCA-neighborhood agreement to route rotation views before refining the prediction."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from dsg_round2_fusion import ROTATION, apply_subtype, fit_subtype, ordered, read_bank, save_case, write_ranking
from dsg_round2_local_memory import LocalMemory, local_votes
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply as postprocess, fit as fit_post, odds
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Routing:
    kind: str
    reliability: float
    calibrate: str


def route(data, neighbor, weight, config):
    p=softmax(ordered(data,ROTATION),axis=2)
    raw=p[:,0]
    confidence=raw.max(1)
    condition=expit(odds(raw))
    gallery=expit(odds(neighbor))
    same=(condition>0.5)==(gallery>0.5)
    decisive=np.maximum(gallery,1-gallery)>=config.reliability
    lesion=raw[:,2]<0.7
    gated=confidence<0.995
    extra=~same & decisive & lesion & (confidence<0.999)
    redundant=same & decisive & lesion & (confidence>=0.95)
    if config.kind=="larger":
        gated |= extra
    elif config.kind=="smaller":
        gated &= ~redundant
    elif config.kind=="both":
        gated=(gated & ~redundant)|extra
    if config.kind.startswith("cascade"):
        if config.kind=="cascade_neighbor":
            gated=(gated & ~redundant)|extra
        anchor, horizontal = raw[gated], p[gated,3]
        joined=(weight[0]*anchor+weight[3]*horizontal)/(weight[0]+weight[3])
        more=(anchor.argmax(1)!=horizontal.argmax(1)) | (joined.max(1)<0.9)
        joined[more]=np.einsum("nvc,v->nc",p[gated][more],weight)
        result=raw.copy()
        result[gated]=joined
        return result, float(1+gated.mean()+2*more.sum()/len(raw))
    result=raw.copy()
    result[gated]=np.einsum("nvc,v->nc",p[gated],weight)
    return result,float(1+3*gated.mean())


def cases():
    for kind in ("normal","larger","smaller","both","cascade","cascade_neighbor"):
        strengths=(0.8,0.9,0.95) if kind in ("larger","smaller","both","cascade_neighbor") else (0.9,)
        for confidence in strengths:
            for calibration in ("original","refit"):
                yield f"{kind}_{confidence}_{calibration}", Routing(kind,confidence,calibration)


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
        banks={s:read_bank(root/"embedding",seed,s) for s in ("val","test")}
        views={s:read_bank(root/"original",seed,s) for s in banks}
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*banks.values(),*views.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Incompatible weight checksum")
        neighbors={}
        for s,b in banks.items():
            if not np.array_equal(b["paths"],views[s]["paths"]) or set(b["paths"]) & set(train["paths"]):
                raise ValueError("Input split mismatch")
            t,x=standardized(feature_bank(train,"mean"),feature_bank(b,"mean"))
            neighbors[s]=local_votes(t,x,train["labels"],LocalMemory("mean",36,"lesion","cosine","adaptive"))
        weight=np.array(archive[seed]["view_weights"])
        memory=Gate("overall",0.995,"adaptive")
        for name,recipe in cases():
            results={s:route(v,neighbors[s],weight,recipe) for s,v in views.items()}
            val=views["val"]["labels"]
            caliber=(archive[seed]["subtype_parameters"] if recipe.calibrate=="original" else
                     fit_subtype(results["val"][0],val).tolist())
            calibrated={s:apply_subtype(p,caliber) for s,(p,_) in results.items()}
            trust=fit_post(calibrated["val"],neighbors["val"],val,memory)
            for s,bank in views.items():
                outputs,changed=postprocess(calibrated[s],neighbors[s],trust,memory)
                fit=dict(trust=trust.tolist(),subtype=caliber,train_sha256=train["sha256"],
                         fusion_weights=weight.tolist(),modified_fraction=float(changed.mean()))
                score=save_case(args.output/name/f"seed{seed}"/s,bank,outputs,recipe,fit,results[s][1])
                rows.append(dict(recipe=name,seed=seed,split=s,**score))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

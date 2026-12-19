"""Fit the strongest inference components again for each candidate checkpoint and input."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, Fusion, apply_subtype, fit_subtype, fit_weights, fuse, ordered, read_bank, save_case, write_ranking
from dsg_round2_local_memory import LocalMemory, local_votes
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Stack:
    view_mode: str
    confidence: float
    calibrate: bool
    memory: str


def recipes():
    yield "single",Stack("raw",0.,False,"none")
    yield "single_memory",Stack("raw",0.,True,"adaptive")
    for views in ("uniform","learned","logit"):
        for memory in ("none","fixed","adaptive"):
            yield f"{views}_{memory}", Stack(views,0.995,True,memory)
    for gate in (0.98,0.999,1.):
        yield f"learned_adaptive_gate{gate}", Stack("learned",gate,True,"adaptive")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views",type=Path)
    parser.add_argument("embeddings",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        train=read_bank(args.embeddings,seed,"train")
        layers={s:read_bank(args.embeddings,seed,s) for s in ("val","test")}
        views={s:read_bank(args.views,seed,s) for s in layers}
        if len({(b["metadata"]["checkpoint_sha256"],b["metadata"]["size"],b["metadata"]["interpolation"])
                for b in (train,*layers.values(),*views.values())}) != 1:
            raise ValueError("Candidate extraction did not use a single preprocessing and checkpoint per seed")
        for s,b in layers.items():
            if (not np.array_equal(b["paths"],views[s]["paths"])
                    or not np.array_equal(b["labels"],views[s]["labels"])
                    or set(train["paths"]) & set(b["paths"])):
                raise ValueError("Disjoint candidate split check failed")
        reference=feature_bank(train,"mean")
        memory_cfg=LocalMemory("mean",36,"lesion","cosine","adaptive")
        neighbor={s:local_votes(*standardized(reference,feature_bank(b,"mean")),
                                train["labels"],memory_cfg) for s,b in layers.items()}
        logits={s:ordered(b,ROTATION) for s,b in views.items()}
        val_labels=views["val"]["labels"]
        for name,recipe in recipes():
            mode="logit" if recipe.view_mode=="logit" else "probability"
            fusion=Fusion(ROTATION,mode,recipe.view_mode in ("learned","logit"),False,recipe.confidence)
            weights=fit_weights(logits["val"],val_labels,fusion)
            raw={s:fuse(x,fusion,weights) for s,x in logits.items()}
            subtype=fit_subtype(raw["val"][0],val_labels).tolist() if recipe.calibrate else None
            adjusted={s:apply_subtype(p,subtype) if subtype is not None else p
                      for s,(p,_) in raw.items()}
            gate=Gate("overall",0.995,recipe.memory)
            trust=None if recipe.memory=="none" else fit(adjusted["val"],neighbor["val"],val_labels,gate)
            for s,bank in views.items():
                probabilities=adjusted[s] if trust is None else apply(adjusted[s],neighbor[s],trust,gate)[0]
                fitted=dict(view_weights=weights.tolist(),subtype=subtype,train_sha256=train["sha256"],
                            trust=trust.tolist() if trust is not None else None, val_sha256=views["val"]["sha256"])
                value=save_case(args.output/name/f"seed{seed}"/s,bank,probabilities,recipe,fitted,raw[s][1])
                rows.append(dict(recipe=name,seed=seed,split=s,**value))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Combine OCA first-order and covariance retrieval, with multiview control."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities,standardized
from dsg_round2_memory_gate import Gate,apply,fit
from dsg_round2_multiview_memory import gallery,query,tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Bilinear:
    kind: str
    fraction: float
    neighbors: int
    trust: str
    bandwidth: str="adaptive"


def reduced(data,kind):
    x=data[kind]
    return np.sign(x)*np.sqrt(np.abs(x))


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
        covariance={s:read_bank(root/"bilinear_oca",seed,s) for s in ("train","val","test")}
        embed={s:read_bank(root/"multiview_embeddings",seed,s) for s in covariance}
        original={s:read_bank(root/"original",seed,s) for s in ("val","test")}
        if {b["metadata"]["checkpoint_sha256"] for b in (*covariance.values(),*embed.values(),*original.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Mismatch in checkpoint for OCA features")
        for s,c in covariance.items():
            if (not np.array_equal(c["paths"],embed[s]["paths"])
                    or not np.array_equal(c["labels"],embed[s]["labels"])):
                raise ValueError(f"Misaligned OCA features for {s}")
        basis=np.array(archive[seed]["view_weights"])
        table=gallery(tensors(embed["train"]),"weighted",basis)
        tlabels=embed["train"]["labels"]
        lesion=tlabels<2
        target=tlabels[lesion]
        base={s:source_probabilities(bank,archive[seed])["round1"] for s,bank in original.items()}
        similarity={}
        for s,b in original.items():
            if not np.array_equal(b["paths"],embed[s]["paths"]) or set(b["paths"]) & set(embed["train"]["paths"]):
                raise ValueError("Query samples must be split-disjoint")
            t,q=standardized(table,query(tensors(embed[s]),"views",basis,b))
            similarity[s]={"mean":q@t[lesion].T}
            for kind in ("covariance","correlation"):
                u,v=standardized(reduced(covariance["train"],kind),reduced(covariance[s],kind))
                similarity[s][kind]=v@u[lesion].T
        for kind in ("covariance","correlation"):
            for fraction in (0.,0.12,0.25,0.5):
                if kind=="correlation" and fraction==0.:
                    continue
                for k in (21,36):
                    votes={}
                    variant=Bilinear(kind,fraction,k,"fixed")
                    for s,matrices in similarity.items():
                        matrix=(1-fraction)*matrices["mean"]+fraction*matrices[kind]
                        votes[s]=votes_from_similarity(matrix,target,variant)
                    for trust in ("fixed","adaptive"):
                        recipe=Bilinear(kind,fraction,k,trust)
                        name=f"{kind}_{fraction}_{k}_{trust}"
                        gate=Gate("overall",0.995,trust)
                        fitted=fit(base["val"][0],votes["val"],original["val"]["labels"],gate)
                        for s,bank in original.items():
                            sample,repeats=base[s]
                            pred,_=apply(sample,votes[s],fitted,gate)
                            meta=dict(trust=fitted.tolist(),first_order_train_sha256=embed["train"]["sha256"],
                                      covariance_train_sha256=covariance["train"]["sha256"])
                            scores=save_case(args.output/name/f"seed{seed}"/s,bank,pred,recipe,meta,repeats)
                            rows.append(dict(recipe=name,seed=seed,split=s,**scores))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

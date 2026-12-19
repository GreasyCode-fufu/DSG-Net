"""Match each reference image across its views without counting it several times."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp,softmax

from dsg_round2_fusion import ordered,read_bank,save_case,write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities,standardized
from dsg_round2_memory_gate import Gate,apply,fit
from dsg_round2_multiview_memory import tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Match:
    gallery: str
    queries: str
    neighbors: int
    trust: str
    bandwidth: str="adaptive"


def pair_metrics(reference,probe,accepted,weights):
    n=len(reference)
    channels=reference.shape[-1]
    reference=reference.reshape(-1,channels)
    results={}
    for start in range(0,len(probe),32):
        query=probe[start:start+32]
        active=accepted[start:start+32]
        similarities=(query.reshape(-1,channels)@reference.T).reshape(
            len(query),4,n,4
        ).transpose(0,2,1,3)
        reductions={
            "max":similarities.max(3),
            "soft":(logsumexp(similarities/0.04,axis=3)-np.log(4))*0.04,
            "aligned":similarities.diagonal(axis1=2,axis2=3),
        }
        for name,pair in reductions.items():
            raw=pair[:,:,0]
            corrected=np.einsum("nqv,v->nq",pair,weights)
            results.setdefault((name,"raw"),[]).append(raw)
            results.setdefault((name,"scheduled"),[]).append(np.where(active[:,None],corrected,raw))
    return {t:np.concatenate(v) for t,v in results.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    refs={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        train=read_bank(root/"multiview_embeddings",seed,"train")
        embed={s:read_bank(root/"multiview_embeddings",seed,s) for s in ("val","test")}
        base={s:read_bank(root/"original",seed,s) for s in embed}
        if {x["metadata"]["checkpoint_sha256"] for x in [train,*embed.values(),*base.values()]} != {
            refs[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Each gallery must use an identical model to its queries")
        for split in base:
            if not np.array_equal(embed[split]["paths"],base[split]["paths"]) or set(train["paths"]) & set(base[split]["paths"]):
                raise ValueError("Invalid query split")
        p={s:source_probabilities(b,refs[seed])["round1"] for s,b in base.items()}
        record=tensors(train)
        channels=record.shape[-1]
        lesion=train["labels"]<2
        computed={}
        for s,b in embed.items():
            q=tensors(b)
            a,v=standardized(record.reshape(-1,channels),q.reshape(-1,channels))
            scheduled=softmax(ordered(base[s],("raw",))[:,0],axis=1).max(1)<0.995
            computed[s]=pair_metrics(a.reshape(record.shape)[lesion],v.reshape(q.shape),
                                     scheduled,np.array(refs[seed]["view_weights"]))
        for name,reference in computed["val"]:
            for k in (21,36):
                for trust in ("fixed","adaptive"):
                    recipe=Match(name,reference,k,trust)
                    key=f"{name}_{reference}_{k}_{trust}"
                    neighbor={s:votes_from_similarity(m[name,reference],train["labels"][lesion],recipe)
                               for s,m in computed.items()}
                    gate=Gate("overall",0.995,trust)
                    alpha=fit(p["val"][0],neighbor["val"],base["val"]["labels"],gate)
                    for s,bank in base.items():
                        values,views=p[s]
                        output,_=apply(values,neighbor[s],alpha,gate)
                        meta=dict(trust=alpha.tolist(),train_sha256=train["sha256"],same_training_image_count=True)
                        stats=save_case(args.output/key/f"seed{seed}"/s,bank,output,recipe,meta,views)
                        rows.append(dict(recipe=key,seed=seed,split=s,**stats))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

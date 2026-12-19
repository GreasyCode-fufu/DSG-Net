"""Generate leave-one-out train targets from the useful OCA conditional gallery."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from dsg_round2_fusion import ordered, read_bank
from dsg_round2_local_memory import LocalMemory, votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import odds
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for seed in SEEDS:
        bank=read_bank(args.embedding,seed,"train")
        descriptor=feature_bank(bank,"mean")
        reference,_=standardized(descriptor,descriptor)
        labels=bank["labels"]
        lesion=labels<2
        embeddings=reference[lesion]
        p=softmax(ordered(bank,("raw",))[:,0],axis=1)
        all_sim=embeddings@embeddings.T
        np.fill_diagonal(all_sim,-np.inf)
        local=votes_from_similarity(all_sim,labels[lesion],LocalMemory(
            "mean",36,"lesion","cosine","adaptive"
        ))
        conditional=expit(odds(local))
        alpha=0.55*(0.3+0.7*2*np.abs(conditional-0.5))
        shifted=expit((1-alpha)*odds(p[lesion])+alpha*odds(local))
        mass=p[lesion,:2].sum(1)
        p[lesion,0]=mass*(1-shifted)
        p[lesion,1]=mass*shifted
        meta={**bank["metadata"],"model":"DSG_oca_memory_teacher","reference_bank_sha256":bank["sha256"],
              "excluded_self_from_training_gallery":True}
        np.savez_compressed(args.output/f"seed{seed}_train.npz",logits=np.log(p.clip(1e-12))[:,None],
                            labels=labels,paths=bank["paths"],views=("raw",),metadata=json.dumps(meta))
        print(f"PASS seed {seed}: {lesion.sum()} leave-one-out lesion targets",flush=True)


if __name__=="__main__":
    main()

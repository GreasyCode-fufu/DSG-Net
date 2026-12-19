"""Compare permutation-consistent and unordered quadrant matching for OCA retrieval."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import corrected, fit_weight, source_probabilities, standardized
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class TileMatch:
    family: str
    neighbors: int
    mode: str
    bandwidth: str = "adaptive"
    threshold: float = 0.995


def scores(train, probe, lesion):
    pooled_train, pooled_probe = standardized(feature_bank(train,"mean"), feature_bank(probe,"mean"))
    pieces, query = train["tiles"], probe["tiles"]
    channels = pieces.shape[-1]
    tiles, query = standardized(pieces.reshape(-1,channels), query.reshape(-1,channels))
    tiles = tiles.reshape(-1,4,channels)[lesion]
    query = query.reshape(-1,4,channels)
    n = len(tiles)
    orientations = [(0,1,2,3),(1,0,3,2),(2,3,0,1),(3,2,1,0),(2,0,3,1),(1,3,0,2)]
    output = {"aligned":[], "unordered":[], "rigid":[]}
    for chunk in np.array_split(query, max(1,len(query)//32)):
        similarity = (chunk.reshape(-1,channels) @ tiles.reshape(-1,channels).T)
        similarity = similarity.reshape(-1,4,n,4).transpose(0,2,1,3)
        output["aligned"].append(similarity.diagonal(axis1=2,axis2=3).mean(2))
        output["unordered"].append((similarity.max(2).mean(2)+similarity.max(3).mean(2))/2)
        output["rigid"].append(np.maximum.reduce([similarity[:,:,np.arange(4),pos].mean(2)
                                                  for pos in orientations]))
    result = {k:np.concatenate(x) for k,x in output.items()}
    result["global"] = pooled_probe @ pooled_train[lesion].T
    result["global_rigid"] = 0.5 * (result["global"]+result["rigid"])
    result["global_unordered"] = 0.5 * (result["global"]+result["unordered"])
    return result


def cases():
    for family in ("global","aligned","unordered","rigid","global_rigid","global_unordered"):
        for k in (12,24,36):
            for mode in ("subtype","log"):
                yield f"{family}_{k}_{mode}", TileMatch(family,k,mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    archive={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        train=read_bank(args.embeddings,seed,"train")
        embeddings={s:read_bank(args.embeddings,seed,s) for s in ("val","test")}
        views={s:read_bank(args.views,seed,s) for s in embeddings}
        for s,query in embeddings.items():
            if not np.array_equal(query["paths"],views[s]["paths"]) or set(train["paths"]) & set(query["paths"]):
                raise ValueError("Invalid train or query split for tile matching")
        if {b["metadata"]["checkpoint_sha256"] for b in (train,*embeddings.values(),*views.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Tile embeddings and classifier were produced by different checkpoints")
        base={s:source_probabilities(v,archive[seed])["round1"] for s,v in views.items()}
        lesion=train["labels"]<2
        sims={s:scores(train,q,lesion) for s,q in embeddings.items()}
        votes={}
        for name,recipe in cases():
            key=recipe.family,recipe.neighbors
            if key not in votes:
                votes[key]={s:votes_from_similarity(d[recipe.family],train["labels"][lesion],recipe)
                            for s,d in sims.items()}
            neighbor=votes[key]
            alpha=fit_weight(base["val"][0],neighbor["val"],views["val"]["labels"],recipe)
            params=dict(alpha=alpha, train_sha256=train["sha256"], val_tile_sha256=embeddings["val"]["sha256"])
            for s,bank in views.items():
                p,count=base[s]
                result=corrected(p,neighbor[s],alpha,recipe)
                metric=save_case(args.output/name/f"seed{seed}"/s,bank,result,recipe,params,count)
                rows.append(dict(recipe=name,seed=seed,split=s,**metric))
        print(f"PASS seed {seed}",flush=True)
    write_ranking(args.output,rows)


if __name__ == "__main__":
    main()

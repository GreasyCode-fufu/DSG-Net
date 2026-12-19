"""Test if acquisition-independent input texture complements OCA gallery evidence."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import evaluate
from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import corrected,fit_weight,source_probabilities,standardized
from dsg_round2_probe import feature_bank
from dsg_round2_views import CLASSES,DATA,SEEDS


def hist(y,bins,weight=None):
    n=np.bincount(y.ravel(),weights=None if weight is None else weight.ravel(),minlength=bins)
    return np.sqrt(n/max(n.sum(),1e-10))


def texture(array):
    pieces=[]
    for grid in (1,2):
        size=len(array)//grid
        for i in range(grid):
            for j in range(grid):
                x=array[i*size:(i+1)*size,j*size:(j+1)*size]
                y=x[1:-1,1:-1]
                dy=x[2:,1:-1]-x[:-2,1:-1]
                dx=x[1:-1,2:]-x[1:-1,:-2]
                magnitude=np.hypot(dx,dy)
                angle=np.mod(np.arctan2(dy,dx),np.pi)
                bins=np.minimum((angle*(8/np.pi)).astype(np.int64),7)
                h,w=y.shape
                valid=[x[a:a+h,b:b+w]>=y for a,b in
                       ((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))]
                bits=np.stack(valid)
                change=(bits!=np.roll(bits,1,axis=0)).sum(0)
                lbp=np.where(change<=2,bits.sum(0),9)
                pieces.extend((hist(bins,8,magnitude),hist(lbp,10)))
    return np.concatenate(pieces)


def extract(path):
    with Image.open(path) as im:
        field=ImageOps.fit(im.convert("L"),(256,256),method=Image.Resampling.BILINEAR)
        central=field.crop((16,16,240,240))
        low=central.resize((112,112),Image.Resampling.BILINEAR)
        return np.concatenate((texture(np.asarray(central,dtype=np.float32)),
                               texture(np.asarray(low,dtype=np.float32))))


def descriptor_set():
    result={}
    for split in ("train","val","test"):
        paths,labels=evaluate.load_test_data(DATA/split,CLASSES)
        features=np.stack([extract(p) for p in paths])
        result[split]=(np.array(paths),labels,features.astype(np.float32))
        print(f"PASS texture {split}: {len(paths)}",flush=True)
    return result


@dataclass(frozen=True)
class Texture:
    texture_fraction: float
    neighbors: int
    mode: str
    bandwidth: str="adaptive"
    threshold: float=0.995


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bank-root",type=Path,default=Path("runs/round2"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    texture_data=descriptor_set()
    selected={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    for seed in SEEDS:
        root=args.bank_root
        embeddings={s:read_bank(root/"embedding",seed,s) for s in texture_data}
        views={s:read_bank(root/"original",seed,s) for s in ("val","test")}
        if {b["metadata"]["checkpoint_sha256"] for b in (*embeddings.values(),*views.values())} != {
            selected[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Different checkpoints")
        for s,(paths,labels,_) in texture_data.items():
            if not np.array_equal(paths,embeddings[s]["paths"]) or not np.array_equal(labels,embeddings[s]["labels"]):
                raise ValueError(f"Unmatched texture samples for {s}")
        train=embeddings["train"]
        mask=train["labels"]<2
        labels=train["labels"][mask]
        p={s:source_probabilities(view,selected[seed])["round1"] for s,view in views.items()}
        similarities={}
        for s in views:
            if not np.array_equal(views[s]["paths"],embeddings[s]["paths"]):
                raise ValueError(f"Unmatched DSG query order for {s}")
            base,probe=standardized(feature_bank(train,"mean"),feature_bank(embeddings[s],"mean"))
            texture_base,texture_probe=standardized(texture_data["train"][2],texture_data[s][2])
            similarities[s]=(probe@base[mask].T, texture_probe@texture_base[mask].T)
        for fraction in (0.,0.1,0.25,0.5,1.):
            for k in (12,24,36):
                for mode in ("subtype","log"):
                    recipe=Texture(fraction,k,mode)
                    name=f"tex{fraction}_{k}_{mode}"
                    votes={s:votes_from_similarity((1-fraction)*sigma[0]+fraction*sigma[1],labels,recipe)
                           for s,sigma in similarities.items()}
                    alpha=fit_weight(p["val"][0],votes["val"],views["val"]["labels"],recipe)
                    for s,bank in views.items():
                        original,visits=p[s]
                        score=save_case(args.output/name/f"seed{seed}"/s,bank,
                                        corrected(original,votes[s],alpha,recipe),recipe,
                                        dict(alpha=alpha,train_sha256=train["sha256"]),visits)
                        rows.append(dict(recipe=name,seed=seed,split=s,**score))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

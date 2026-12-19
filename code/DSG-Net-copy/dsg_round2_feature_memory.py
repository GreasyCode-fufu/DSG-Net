"""Test retrieval-guided feature correction inside DSG-Net, before classification."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from torch.nn import functional as F

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_probe import feature_bank
from dsg_round2_views import CLASSES,DATA,SEEDS
from models.dsg_tuning import Recipe,build


@dataclass(frozen=True)
class Residual:
    gain: float
    spatial: str
    neighbors: int=21


def gallery(train,device):
    descriptor=torch.from_numpy(feature_bank(train,"mean")).to(device)
    center=descriptor.mean(0)
    scale=descriptor.std(0,correction=0).clamp_min(0.02).sqrt()
    keys=F.normalize((descriptor-center)/scale,dim=1)
    return descriptor,center,scale,keys


def estimate(x,index,k):
    vectors,center,scale,keys=index
    descriptor=x.float().mean((-2,-1))
    similarity=F.normalize((descriptor-center)/scale,dim=1) @ keys.T
    score,pos=similarity.topk(k,dim=1)
    weight=((score-score[:,0:1])/0.035).softmax(1)
    target=(vectors[pos]*weight[:,:,None]).sum(1)
    delta=target-descriptor
    # Preserve the channel mean and keep the retrieval correction within the train scale.
    delta=delta-delta.mean(1,keepdim=True)
    delta=torch.maximum(torch.minimum(delta,1.5*scale.square()),-1.5*scale.square())
    return delta[...,None,None]


def run_prefix(model,x):
    for stage in range(3):
        x=model.stages[stage](model.downsample_layers[stage](x))
        if stage in model.oca_ids:
            x=getattr(model,f"oca{stage}")(x)
    return x


def run_tail(model,x):
    x=model.stages[3](model.downsample_layers[3](x))
    return model.head(model.norm(x.mean((-2,-1))))


def cases():
    yield "control",Residual(0.,"uniform")
    for gamma in (0.05,0.15,0.35):
        for region in ("uniform","detail"):
            yield f"feature_memory_{region}_{gamma}",Residual(gamma,region)


@torch.inference_mode()
def evaluate_bank(model,paths,transform,index,device):
    result={name:[] for name,_ in cases()}
    for start in range(0,len(paths),64):
        images=[]
        for path in paths[start:start+64]:
            with Image.open(path) as im:
                images.append(transform(im.convert("RGB")))
        middle=run_prefix(model,torch.stack(images).to(device))
        change=estimate(middle,index,21)
        high=middle-F.avg_pool2d(middle,3,stride=1,padding=1,count_include_pad=False)
        energy=high.float().square().mean(1,keepdim=True).add(1e-6).sqrt()
        region=(energy/(energy.mean((-2,-1),keepdim=True)+1e-6)).clamp(0.35,2.50)
        for name,recipe in cases():
            delta=change if recipe.spatial=="uniform" else change*region
            logits=run_tail(model,middle+recipe.gain*delta)
            result[name].append(logits.float().cpu().numpy())
    return {k:softmax(np.concatenate(v).astype(np.float64),axis=1) for k,v in result.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--embedding",type=Path,default=Path("runs/round2/embedding"))
    parser.add_argument("--views",type=Path,default=Path("runs/round2/original"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    records={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows=[]
    device=torch.device("cuda")
    for seed in SEEDS:
        train=read_bank(args.embedding,seed,"train")
        saved=records[seed]
        checkpoint=Path(saved["checkpoint"])
        checksum=sha256_file(checkpoint)
        if {checksum,train["metadata"]["checkpoint_sha256"]}!={saved["checkpoint_sha256"]}:
            raise ValueError("Gallery did not come from the current checkpoint")
        make=build(Recipe())
        make.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        make=make.to(device).eval()
        if make.ptg_ids or make.gds is not None or 3 in make.oca_ids:
            raise ValueError("Expected the published DSG model topology")
        norm=argparse.Namespace(weights=str(checkpoint),norm_mean=None,norm_std=None,run_meta=None)
        mean,std,_=evaluate.resolve_norm(norm)
        transform=evaluate.build_transform(224,mean,std)
        library=gallery(train,device)
        for split in ("val","test"):
            source=read_bank(args.views,seed,split)
            if (source["metadata"]["checkpoint_sha256"]!=checksum
                    or set(source["paths"]) & set(train["paths"])):
                raise ValueError("Disjoint split and checkpoint check failed")
            predictions=evaluate_bank(make,source["paths"],transform,library,device)
            for name,recipe in cases():
                stat=save_case(args.output/name/f"seed{seed}"/split,source,predictions[name],recipe,
                               dict(train_sha256=train["sha256"],same_seed=True),1.)
                rows.append(dict(recipe=name,seed=seed,split=split,**stat))
            print(f"PASS seed {seed} {split}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

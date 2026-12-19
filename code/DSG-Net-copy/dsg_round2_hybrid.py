"""Test explicit OCA/DOSE grafts against the calibrated CLE control on the same images."""
import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import read_bank,save_case,write_ranking
from dsg_round2_views import SEEDS,predict_views,preprocessor
from models.optimize.convnext_cle_dsg import _DOSECore,_OCACore

VIEW_ORDER=("raw","flip_h","flip_v","flip_hv")


@dataclass(frozen=True)
class Graft:
    oca: float
    dose: float
    views: int


def load_from(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def donor_model(donor):
    load_from("models.convnext",donor/"models/convnext.py")
    return load_from("_round2_cle_architecture",donor/"models/cle_net.py").OptimizedCLENet()


def transplant(model,state):
    for stage,width in ((1,192),(2,384)):
        name=f"oca{stage}"
        gate=_OCACore(width)
        prefix=name+"."
        gate.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)})
        setattr(model,name,gate)
    for block_index in (2,5,8):
        block=model.stages[2][block_index]
        block.dsg_strip=_DOSECore(384,15)
        prefix=f"stages.2.{block_index}.dose."
        block.dsg_strip.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)})
        original=block.dwconv.forward

        def forwarded(x,native=original,module=block):
            y=native(x)
            if model.dose_gain:
                y=y+model.dose_gain*(module.dsg_strip(y)-y)
            return y

        block.dwconv.forward=forwarded

    def raw_forward(x):
        for stage in range(4):
            x=model.stages[stage](model.downsample_layers[stage](x))
            if model.oca_gain and stage in (1,2):
                layer=getattr(model,f"oca{stage}")
                x=x+model.oca_gain*(layer(x)-x)
        return model.head(model.norm(x.mean((-2,-1))))

    model.forward=raw_forward
    return model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--donor",type=Path,default=Path("../CLE-Net-Optimized"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda")
    rows=[]
    donor=args.donor.resolve()
    hashes={}
    for line in (donor/"provenance/checkpoints.sha256").read_text().splitlines():
        digest,rel=line.split(maxsplit=1)
        hashes[rel]=digest
    seed_refs={r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    for seed in SEEDS:
        checkpoint_ref=seed_refs[seed]
        a=Path(checkpoint_ref["checkpoint"])
        rel=f"checkpoints/seed{seed}/model_best.pth"
        b=donor/rel
        sha_a,sha_b=sha256_file(a),sha256_file(b)
        if sha_a!=checkpoint_ref["checkpoint_sha256"] or sha_b!=hashes[rel]:
            raise ValueError("Hybrid input weights failed verification")
        native=donor_model(donor)
        native.load_state_dict(torch.load(b,map_location="cpu",weights_only=True))
        model=transplant(native,torch.load(a,map_location="cpu",weights_only=True)).to(device).eval()
        norm=argparse.Namespace(weights=str(b),norm_mean=None,norm_std=None,run_meta=None)
        mean,std,_=evaluate.resolve_norm(norm)
        transform=preprocessor(224,mean,std,"bicubic")
        for s in ("val","test"):
            cle=read_bank(Path("runs/round2/cle_teacher"),seed,s)
            dsg=read_bank(Path("runs/round2/original"),seed,s)
            if ([Path(x).resolve() for x in cle["paths"]]!=[Path(x).resolve() for x in dsg["paths"]]
                    or not np.array_equal(cle["labels"],dsg["labels"])):
                raise ValueError("Donor and recipient splits do not match")
            combos={"cle_control":(0.,0.),"oca":(1.,0.),"dose":(0.,1.),
                    "joint":(1.,1.),"joint_high":(2.,2.)}
            for key,(oca,dose) in combos.items():
                model.oca_gain,model.dose_gain=oca,dose
                logits=predict_views(model,dsg["paths"],transform,VIEW_ORDER,32,device)["logits"]
                probabilities=torch.from_numpy(logits).softmax(2)
                combined=0.5*probabilities[:,0]+probabilities[:,1:].sum(1)/6
                bias=model.fitted_class_bias.detach().cpu()
                if key=="cle_control":
                    control=(combined.clamp_min(1e-30).log()+bias).softmax(1).numpy()
                    if not np.array_equal(control.argmax(1),cle["probabilities"].argmax(1)):
                        raise ValueError("CLE-only graft control did not reproduce the donor decisions")
                for views,p in ((1,probabilities[:,0]),(4,combined)):
                    p=(p.clamp_min(1e-30).log()+bias).softmax(1).numpy()
                    name=f"{key}_{views}view"
                    params=dict(cle_sha256=sha_b,dsg_sha256=sha_a,loaded_only_dsg_module_weights=True)
                    info=save_case(args.output/name/f"seed{seed}"/s,dsg,p,Graft(oca,dose,views),
                                   params,float(views))
                    rows.append(dict(recipe=name,seed=seed,split=s,**info))
            print(f"PASS seed {seed} {s}",flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Interpolate matching ConvNeXt parameters while preserving DSG OCA and DOSE."""
import argparse
import json
from pathlib import Path

import torch

from consensus_manifest import sha256_file

CASES = {
    "shared25":("shared",0.25),
    "shared50":("shared",0.50),
    "shared75":("shared",0.75),
    "shared100":("shared",1.0),
    "early50":("early",0.50),
    "late50":("late",0.50),
    "late100":("late",1.0),
    "head50":("head",0.50),
}


def include(name, scope):
    parts=name.split(".")
    if ".dose." in name or parts[0].startswith("oca"):
        return False
    if scope=="shared":
        return parts[0] in ("downsample_layers","stages","norm","head")
    if scope=="head":
        return parts[0] in ("norm","head")
    if parts[0] in ("norm","head"):
        return scope=="late"
    if parts[0] not in ("downsample_layers","stages"):
        return False
    return (int(parts[1])>=2) == (scope=="late")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--donor",type=Path,default=Path("../CLE-Net-Optimized"))
    parser.add_argument("--list",action="store_true")
    args=parser.parse_args()
    if args.list:
        print("\n".join(CASES))
        return
    if args.output is None:
        parser.error("output required")
    expected={}
    for line in (args.donor/"provenance/checkpoints.sha256").read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        expected[path]=digest
    originals=json.loads(Path("docs/SELECTED_MODEL.json").read_text())["trials"]
    torch.set_num_threads(2)
    for record in originals:
        seed=record["seed"]
        reference=Path(record["weights"])
        rel=f"checkpoints/seed{seed}/model_best.pth"
        donor=args.donor/rel
        old_sha,new_sha=sha256_file(reference),sha256_file(donor)
        if old_sha!=record["checkpoint_sha256"] or new_sha!=expected[rel]:
            raise ValueError(f"Weight hash mismatch for seed {seed}")
        a=torch.load(reference,map_location="cpu",weights_only=True)
        b=torch.load(donor,map_location="cpu",weights_only=True)
        meta0=json.loads(reference.with_name("run_meta.json").read_text())
        meta1=json.loads(donor.with_name("run_meta.json").read_text())
        if any(meta0[k]!=meta1[k] for k in ("norm_mean","norm_std")):
            raise ValueError("Transfer checkpoint normalizations are different")
        for name,(scope,fraction) in CASES.items():
            transferable=[k for k,v in a.items() if include(k,scope) and k in b and v.shape==b[k].shape]
            if not transferable or not any(a[k].is_floating_point() for k in transferable):
                raise ValueError(f"No compatible parameters for {scope}")
            content=dict(a)
            for k in transferable:
                if content[k].dtype!=b[k].dtype or not content[k].is_floating_point():
                    raise ValueError(f"Dtype mismatch on {k}")
                content[k]=torch.lerp(a[k],b[k],fraction)
            folder=args.output/"weights"/name/f"seed{seed}"
            folder.mkdir(parents=True,exist_ok=False)
            checkpoint=folder/"model_best.pth"
            torch.save(content,checkpoint)
            meta={**meta0,"transfer_scope":scope,"fraction":fraction,"interpolated_count":len(transferable),
                  "reference_sha256":old_sha,"donor_sha256":new_sha,"result_sha256":sha256_file(checkpoint)}
            (folder/"run_meta.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(f"PASS seed {seed} weight transfer",flush=True)


if __name__=="__main__":
    main()

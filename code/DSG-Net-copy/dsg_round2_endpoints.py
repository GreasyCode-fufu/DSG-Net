"""Create a stable same-seed interpolation back to the historical checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from consensus_manifest import sha256_file
from models.dsg_round2 import is_round2_parameter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("model")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    records=json.loads(Path("docs/SELECTED_MODEL.json").read_text())["trials"]
    for record in records:
        seed=record["seed"]
        original=Path(record["weights"])
        source=args.source/"training"/args.model/f"seed{seed}"/args.model
        last=source/"model_epoch_ema.pth"
        src_sha=sha256_file(original)
        if src_sha!=record["checkpoint_sha256"]:
            raise ValueError("Original checkpoint mismatch")
        a=torch.load(original,map_location="cpu",weights_only=True)
        b=torch.load(last,map_location="cpu",weights_only=True)
        missing=set(b)-set(a)
        if set(a)-set(b) or any(not is_round2_parameter(k) for k in missing):
            raise ValueError(f"Unexpected checkpoint layout for {args.model} {seed}")
        values={k:torch.lerp(a[k] if k in a else torch.zeros_like(v),v,0.50)
                for k,v in b.items()}
        destination=args.output/"weights"/f"seed{seed}"
        destination.mkdir(parents=True,exist_ok=False)
        checkpoint=destination/"model_best.pth"
        torch.save(values,checkpoint)
        meta=json.loads((source/"run_meta.json").read_text())
        meta.update(anchor_sha256=src_sha,ema_sha256=sha256_file(last),interpolation_fraction=0.5,
                    checkpoint_sha256=sha256_file(checkpoint))
        (destination/"run_meta.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()

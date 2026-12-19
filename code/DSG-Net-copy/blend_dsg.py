"""Compare same-seed interpolation between historical and retrained DSG weights."""
import argparse
import json
from pathlib import Path

import torch

from consensus_manifest import sha256_file
from models.dsg_warm import WARM
from run_dsg_trial import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("fraction", type=float, choices=(0.25, 0.5))
    parser.add_argument("--source", type=Path, default=Path("runs/full"))
    parser.add_argument("--models", choices=WARM, nargs="+", default=["full_control", "full_joint"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    records = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())["trials"]
    for record in records:
        seed = record["seed"]
        origin = Path(record["weights"])
        reference = torch.load(origin, map_location="cpu", weights_only=True)
        if sha256_file(origin) != record["checkpoint_sha256"]:
            raise ValueError("Original checkpoint hash mismatch")
        for variant in args.models:
            path = args.source / f"training/{variant}/seed{seed}/{variant}/model_best.pth"
            updated = torch.load(path, map_location="cpu", weights_only=True)
            if reference.keys() != updated.keys():
                raise ValueError("Inconsistent DSG checkpoints")
            blended = {key: torch.lerp(value, updated[key], args.fraction)
                       for key, value in reference.items()}
            destination = args.batch / "weights" / variant / f"seed{seed}"
            destination.mkdir(parents=True, exist_ok=False)
            checkpoint = destination / "model_best.pth"
            torch.save(blended, checkpoint)
            meta = json.loads(path.with_name("run_meta.json").read_text())
            meta.update(interpolated_fraction=args.fraction, original_sha256=record["checkpoint_sha256"],
                        retrained_sha256=sha256_file(path), blended_sha256=sha256_file(checkpoint))
            (destination / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()

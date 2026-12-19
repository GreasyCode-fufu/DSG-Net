"""Replay the selected fourth-round DSG experiment after its checkout was moved."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

DATA = Path(__file__).resolve().parent
CHECKOUT = DATA.parent / "DSG-Net-copy"
ROUND = DATA / "round4"
BASE = "cap0.775_penalty0.075_gate0.998_balanced_k36"
SEEDS = (42, 43, 44)
OLD_ROOTS = (
    Path("/home/login/data/cle/auto/prueNetwork/DSG-Net-copy"),
    Path("/data/cle/auto/prueNetwork/DSG-Net-copy"),
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def relocated_checkpoint(value):
    archived = Path(value)
    for previous in OLD_ROOTS:
        if archived.is_relative_to(previous):
            return CHECKOUT / archived.relative_to(previous)
    return archived


def prepare_fit(source, target):
    for seed in SEEDS:
        relative = Path(f"seed{seed}/val/provenance.json")
        meta = json.loads((source / relative).read_text())
        path = relocated_checkpoint(meta["checkpoint"])
        if sha256(path) != meta["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum differs for seed {seed}: {path}")
        meta["checkpoint"] = str(path)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the six val/test evaluations")
    parser.add_argument("--python", type=Path,
                        default=Path("/home/login/miniconda3/envs/sunfuxiang/bin/python"))
    args = parser.parse_args()
    output = args.output.resolve()
    reference = json.loads((ROUND / "final/archive_replay.json").read_text())
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "2")
    with tempfile.TemporaryDirectory(prefix="dsg-round4-") as temp:
        base = Path(temp) / BASE
        normal = Path(temp) / "normal"
        affine = Path(temp) / "affine"
        prepare_fit(ROUND / "selected/base" / BASE, base)
        prepare_fit(ROUND / "selected/fit", normal)
        prepare_fit(ROUND / "selected/final_affine/fit", affine)
        subprocess.run([
            str(args.python.resolve()), "run_dsg_round4_onepass_live.py", str(base),
            str(CHECKOUT / "runs/round4/blend65_policy_grid.bank/train"), str(output),
            "--alternative-gallery", str(CHECKOUT / "runs/round4/blend35_policy_grid.bank/train"),
            "--normal-case", str(normal), "--calibration-case", str(affine),
        ], cwd=CHECKOUT, env=env, check=True)
    for row in reference["results"]:
        path = output / f"seed{row['seed']}" / row["split"] / "predictions.csv"
        if sha256(path) != row["predictions_sha256"]:
            raise ValueError(f"Predictions differ from the reference: {path}")
    print("PASS: all six prediction files match the archived SHA-256 values.")


if __name__ == "__main__":
    main()

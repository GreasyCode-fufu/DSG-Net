"""Compare single-forward DSG checkpoints blended within the same seed and architecture."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_views import CLASSES, DATA, SEEDS, predict_views
from models.dsg_warm import build_warm

WEIGHT_ROOT = Path("runs/round4")


@dataclass(frozen=True)
class Blend:
    donor: str
    region: str
    fraction: float


def donor_path(name, seed):
    if name == "r2_full_decay":
        base = Path("runs/r2_full") if seed != 44 else Path("runs/round3/train_controls")
    else:
        base = WEIGHT_ROOT / "matched"
    return base / "training" / name / f"seed{seed}" / name / "model_best.pth"


def include(key, scope):
    if scope == "all":
        return True
    if scope == "modules":
        return ".dose." in key or key.startswith(("oca1.", "oca2."))
    return key.startswith(("stages.3.", "head.", "norm."))


def cases(name):
    for region, amounts in (("all", (0.15, 0.35, 0.65)), ("modules", (0.15, 0.35, 0.65)),
                             ("final_stage", (0.15, 0.35, 0.65))):
        for amount in amounts:
            yield f"{name}_{region}_{amount:g}", Blend(name, region, amount)


def same_origin(meta, expected):
    origin = meta["pretrained_load"]["checkpoint_sha256"]
    if origin != expected:
        raise ValueError("Weight blending requires the same ImageNet checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("donor", choices=("r2_full_decay", "r4_dsg", "r4_dihedral", "r4_prior"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--whole-model-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {r["seed"]:r for r in json.loads(Path("docs/SELECTED_MODEL.json").read_text())["trials"]}
    device = torch.device("cuda")
    transform = evaluate.build_transform(224, (0.485,0.456,0.406), (0.229,0.224,0.225))
    rows = []
    for seed in SEEDS:
        old = Path(archived[seed]["weights"])
        other = donor_path(args.donor, seed)
        fingerprint = sha256_file(old)
        new_fingerprint = sha256_file(other)
        if archived[seed]["checkpoint_sha256"] != fingerprint:
            raise ValueError("Historical primary DSG checkpoint changed")
        old_meta = json.loads(old.with_name("run_meta.json").read_text())
        donor_meta = json.loads(other.with_name("run_meta.json").read_text())
        same_origin(donor_meta, old_meta["pretrained_load"]["checkpoint_sha256"])
        if donor_meta["seed"] != seed or donor_meta["model"] != args.donor:
            raise ValueError("Unexpected source model or training seed")
        baseline = torch.load(old, weights_only=True, map_location="cpu")
        alternate = torch.load(other, weights_only=True, map_location="cpu")
        if (baseline.keys() != alternate.keys()
                or any(baseline[k].shape != alternate[k].shape for k in baseline)):
            raise ValueError("Incompatible DSG weight layout")
        bank = {s:read_bank(Path("runs/round2/original"), seed, s) for s in ("val","test")}
        model = build_warm("r4_dsg").to(device).eval()
        for name, recipe in cases(args.donor):
            if args.whole_model_only and recipe.region != "all":
                continue
            state = {k:torch.lerp(t, alternate[k], recipe.fraction)
                     if t.is_floating_point() and include(k, recipe.region) else t
                     for k,t in baseline.items()}
            destination = args.output / name / f"seed{seed}"
            destination.mkdir(parents=True)
            path = destination / "model_best.pth"
            torch.save(state, path)
            checksum = sha256_file(path)
            normalization = {key:old_meta[key] for key in ("norm_mean", "norm_std", "norm_source")}
            if any(donor_meta[key] != value for key,value in normalization.items()):
                raise ValueError("Source checkpoint input normalization differs")
            (destination / "run_meta.json").write_text(json.dumps({
                **normalization, "checkpoint_sha256": checksum, "img_size": 224, "seed": seed
            }, indent=2) + "\n")
            model.load_state_dict(state)
            for s, b in bank.items():
                paths, labels = evaluate.load_test_data(DATA / s, CLASSES)
                if not (np.array_equal(paths, b["paths"]) and np.array_equal(labels, b["labels"])):
                    raise ValueError("Paired result paths differ from the original DSG bank")
                result = predict_views(model, paths, transform, ("raw",), 64, device)
                probabilities = softmax(result["logits"][:, 0].astype(np.float64), axis=1)
                row_bank = {**b, "metadata":dict(seed=seed, split=s, architecture="r4_dsg",
                            weights=str(path), checkpoint_sha256=checksum)}
                meta = dict(anchor_checkpoint_sha256=fingerprint, donor_checkpoint_sha256=new_fingerprint,
                            donor_path=str(other), original_architecture="convnext_tiny_cle_oca_strip")
                metric = save_case(destination / s, row_bank, probabilities, recipe, meta, 1.)
                rows.append(dict(recipe=name, seed=seed, split=s, **metric))
        print("PASS interpolated weights", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

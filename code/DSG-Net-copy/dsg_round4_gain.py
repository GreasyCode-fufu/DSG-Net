"""Check learned OCA and DOSE branch contributions from the same trained weight."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS
from models.dsg_warm import build_warm


@dataclass(frozen=True)
class Gains:
    oca: float
    dose: float


def gain_specs():
    for a,b in ((1.,1.), (0.,1.), (1.,0.), (0.,0.), (2.,1.), (1.,2.), (2.,2.), (4.,1.), (1.,4.)):
        yield f"gain_oca{a:g}_dose{b:g}", Gains(a,b)


def preprocess(bank, info):
    mean, std, _ = evaluate.resolve_norm(info)
    transform = evaluate.build_transform(224, mean, std)
    result = []
    for file in bank["paths"]:
        with Image.open(file) as image:
            result.append(transform(image.convert("RGB")))
    return torch.stack(result, 0)


@torch.inference_mode()
def predict(model, data):
    outputs = [model(block.cuda()).float().cpu().numpy() for block in data.split(64)]
    return softmax(np.concatenate(outputs).astype(np.float64), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        model = build_warm(args.model).cuda().eval()
        folder = args.batch / "training" / args.model / f"seed{seed}" / args.model
        weight = folder / "model_best.pth"
        sha = sha256_file(weight)
        original = torch.load(weight, map_location="cpu", weights_only=True)
        params = dict(model.named_parameters())
        gains = {n:p for n,p in params.items() if n.endswith(".r4_adapter.gain")}
        if not gains:
            raise ValueError("The requested checkpoint has no fourth-round adapters")
        model.load_state_dict(original, strict=True)
        info = argparse.Namespace(weights=str(weight), norm_mean=None, norm_std=None, run_meta=None)
        banks = {s:read_bank(Path("runs/round2/original"),seed,s) for s in ("val","test")}
        images = {s:preprocess(b,info) for s,b in banks.items()}
        for name,recipe in gain_specs():
            with torch.no_grad():
                for n,p in gains.items():
                    p.copy_(original[n] * (recipe.oca if n.startswith("oca") else recipe.dose))
            for s, b in banks.items():
                prior = args.batch / args.model / f"seed{seed}" / s / "provenance.json"
                if json.loads(prior.read_text())["checkpoint_sha256"] != sha:
                    raise ValueError("Ablation touched a different checkpoint from the trained control")
                data = dict(**b)
                data["metadata"] = dict(seed=seed, split=s, checkpoint_sha256=sha, model=args.model,
                                        weights=str(weight), variant="gain_sensitivity")
                score = save_case(args.output / name / f"seed{seed}" / s, data, predict(model,images[s]),
                                  recipe, dict(inference_gain_ablation=True), 1.)
                rows.append(dict(recipe=name, seed=seed, split=s, **score))
        print("PASS learned gain ablation", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

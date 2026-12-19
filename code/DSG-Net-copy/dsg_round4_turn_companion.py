"""Measure whether a separately trained DSG adds evidence after orthogonal views."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import ordered, read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS
from dsg_round3_companion import Companion, available_variants, companion_bank, features, fit_companion, fuse

ANCHORS = (
    "turns_supplement_both_cosine_0.97",
    "turns_supplement_both_reciprocal_0.97",
    "turns_supplement_prob_reciprocal_0.97",
)
HISTORY = Path("runs/round3/orthogonal_grid")
SECONDARIES = {"full_joint_views": "full_joint", "distill_views": "distill_blend"}
BLENDS = {"blend35": "r2_full_decay_all_0.35", "blend65": "r2_full_decay_all_0.65"}


def estimate(banks, wanted, seed, historical):
    if wanted not in SECONDARIES:
        extra = available_variants()
        if wanted in BLENDS:
            extra[wanted] = {s:Path("runs/round4/historical_blend_grid") / BLENDS[wanted] for s in SEEDS}
        if wanted.startswith("r4_"):
            extra[wanted] = {s: Path("runs/round4/matched") / wanted for s in SEEDS}
        return companion_bank(extra[wanted][seed], seed, banks)
    raw = {s:read_bank(historical / SECONDARIES[wanted], seed, s) for s in banks}
    digests = {b["metadata"]["checkpoint_sha256"] for b in raw.values()}
    if len(digests) != 1:
        raise ValueError("Mixed alternate checkpoints")
    for s, b in banks.items():
        if not (np.array_equal(b["paths"], raw[s]["paths"]) and
                np.array_equal(b["labels"], raw[s]["labels"])):
            raise ValueError("Alternate bank and original inputs differ")
    return {s:softmax(ordered(b, ("raw",))[:, 0], axis=1) for s, b in raw.items()}, digests.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--orthogonal-root", type=Path, default=HISTORY)
    parser.add_argument("--historical-root", type=Path, default=Path("runs/round2"))
    parser.add_argument("--models", nargs="+", default=("full_joint_views", "distill_views",
                                                        "r2_full_decay", "r3_spectral_joint"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        bank = {s:read_bank(args.historical_root / "original", seed, s) for s in ("val", "test")}
        secondary = {name:estimate(bank, name, seed, args.historical_root) for name in args.models}
        for label in ANCHORS:
            family = args.orthogonal_root / label
            before = {s:read_probabilities(family, seed, s, b) for s,b in bank.items()}
            parts = {s:family / f"seed{seed}" / s for s in bank}
            cost = {s:json.loads((p / "results.json").read_text())["mean_views_per_image"]
                    for s,p in parts.items()}
            config = json.loads((parts["val"] / "provenance.json").read_text())
            graph_name = config["fusion"]["graph"]
            gates = {s:features(before[s], b) for s,b in bank.items()}
            for model, (probs, checksum) in secondary.items():
                for route in ("majority", "broad", "always"):
                    masks = {s:g[route] for s,g in gates.items()}
                    for channel in ("normal", "subtype", "both"):
                        recipe = Companion(graph_name, model, route, channel)
                        alpha = fit_companion(before["val"], probs["val"], masks["val"],
                                              bank["val"]["labels"], channel)
                        name = f"{label}__{model}_{route}_{channel}"
                        for s, b in bank.items():
                            values = fuse(before[s], probs[s], masks[s], alpha)
                            calls = cost[s] + (masks[s].mean() if alpha.any() else 0)
                            meta = dict(trust=alpha.tolist(), reference_turn_policy=str(family),
                                        companion_checkpoint_sha256=checksum,
                                        train_sha256=config["parameters"]["train_sha256"])
                            metric = save_case(args.output / name / f"seed{seed}" / s, b,
                                               values, recipe, meta, calls)
                            rows.append(dict(recipe=name, seed=seed, split=s, **metric))
        print("PASS turn companion", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

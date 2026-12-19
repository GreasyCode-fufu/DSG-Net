"""Compare complementary checkpoints within a seed, with independent validation fitting."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, ordered, read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight, source_probabilities
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Companion:
    checkpoints: tuple
    base: str
    mode: str
    threshold: float
    companion_views: tuple


def cases():
    for sources in (("joint",), ("distill",), ("joint", "distill")):
        for base in ("single", "round1"):
            for nearby in (("raw",), ROTATION):
                for mode in ("mean", "log", "subtype"):
                    side = "single" if len(nearby) == 1 else "four"
                    name = f"{'_'.join(sources)}_{base}_{side}_{mode}"
                    yield name, Companion(sources, base, mode, 0.995, nearby)


def companion_probabilities(banks, recipe):
    logits = np.concatenate([ordered(banks[name], recipe.companion_views) for name in recipe.checkpoints], axis=1)
    return softmax(logits, axis=2).mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {x["seed"]: x for x in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        root = args.bank_root
        main = {s:read_bank(root/"original", seed, s) for s in ("val", "test")}
        sources = {"joint":root/"full_joint", "distill":root/"distill_blend"}
        other = {s:{name:read_bank(bank_dir, seed, s) for name, bank_dir in sources.items()} for s in main}
        for s, banks in other.items():
            for name, bank in banks.items():
                if not np.array_equal(main[s]["paths"], bank["paths"]) or not np.array_equal(main[s]["labels"], bank["labels"]):
                    raise ValueError(f"Unmatched samples for {name} seed {seed} {s}")
                if bank["metadata"]["checkpoint_sha256"] != other["val"][name]["metadata"]["checkpoint_sha256"]:
                    raise ValueError(f"Unmatched companion checkpoint for {name}")
        if main["val"]["metadata"]["checkpoint_sha256"] != archived[seed]["checkpoint_sha256"]:
            raise ValueError("Unexpected anchor checkpoint")
        probabilities = {s:source_probabilities(bank, archived[seed]) for s, bank in main.items()}
        for label, recipe in cases():
            companion = {s:companion_probabilities(other[s], recipe) for s in main}
            alpha = fit_weight(probabilities["val"][recipe.base][0],
                               companion["val"], main["val"]["labels"], recipe)
            for s, bank in main.items():
                base, views = probabilities[s][recipe.base]
                result = corrected(base, companion[s], alpha, recipe)
                count = views + np.mean(base.max(1) < recipe.threshold) * len(recipe.checkpoints) * len(recipe.companion_views)
                hashes = {name:other[s][name]["metadata"]["checkpoint_sha256"] for name in recipe.checkpoints}
                params = dict(alpha=alpha, companion_checkpoint_sha256=hashes)
                score = save_case(args.output/label/f"seed{seed}"/s, bank, result, recipe, params, float(count))
                rows.append(dict(recipe=label, seed=seed, split=s, **score))
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

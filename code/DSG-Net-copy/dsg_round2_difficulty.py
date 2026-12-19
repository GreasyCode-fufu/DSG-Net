"""Compute class-normalized train sampling weights from teacher view disagreements."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from dsg_round2_fusion import read_bank
from dsg_round2_views import DATA, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train_root = (DATA/"train").resolve()
    for seed in SEEDS:
        bank = read_bank(args.bank, seed, "train")
        if not all(train_root in Path(p).resolve().parents for p in bank["paths"]):
            raise ValueError("Sampling weights require original training images")
        labels = bank["labels"]
        logits = bank["logits"]
        probability = softmax(logits, axis=2)
        target = np.take_along_axis(probability, labels[:,None,None], axis=2).squeeze(2)
        loss = -np.log(target.clip(1e-9))
        risk = 0.7 * loss.mean(1) + 0.3 * loss.max(1)
        weights = np.ones(len(labels))
        for label in np.unique(labels):
            here = labels == label
            percentile = rankdata(risk[here]) / here.sum()
            adjusted = 0.75 + 2.75 * percentile**5
            weights[here] = adjusted/adjusted.mean()
        paths = [str(Path(p).resolve()) for p in bank["paths"]]
        report = dict(seed=seed, split="train", bank_sha256=bank["sha256"],
                      checkpoint_sha256=bank["metadata"]["checkpoint_sha256"],
                      weights=dict(zip(paths, weights.tolist(), strict=True)))
        (args.output/f"seed{seed}.json").write_text(json.dumps(report)+"\n")
        print(seed, float(weights.min()), float(weights.max()), flush=True)


if __name__ == "__main__":
    main()

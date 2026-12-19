"""Test training-only nearest-neighbor corrections to DSG-Net probabilities."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax

from dsg_round2_fusion import (
    ROTATION, Fusion, apply_subtype, fuse, ordered, read_bank, save_case, write_ranking,
)
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Memory:
    embedding: str
    neighbors: int
    base: str
    mode: str
    threshold: float
    balanced: bool = True


def unit_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)


def standardized(train, query):
    center = train.mean(0)
    scale = np.sqrt(train.std(0).clip(0.02))
    return unit_rows((train-center) / scale), unit_rows((query-center) / scale)


def similarities(train, query, family):
    if family != "joint":
        reference, probe = standardized(train[family], query[family])
        return probe @ reference.T
    deep, middle = [similarities(train, query, name) for name in ("deep", "middle")]
    return 0.65 * deep + 0.35 * middle


def vote(scores, labels, k, balanced):
    nearest = np.argpartition(-scores, k-1, axis=1)[:, :k]
    similarity = np.take_along_axis(scores, nearest, axis=1)
    index = labels[nearest]
    weight = softmax(similarity / 0.035, axis=1)
    if balanced:
        weight /= np.sqrt(np.bincount(labels)[index])
    counts = (weight[..., None] * (index[..., None] == np.arange(3))).sum(1)
    counts /= counts.sum(1, keepdims=True)
    return 0.98 * counts + 0.02 / 3


def corrected(base, neighbor, weight, recipe):
    mask = base.max(1) < recipe.threshold
    result = base.copy()
    original, local = base[mask], neighbor[mask]
    if recipe.mode == "mean":
        result[mask] = (1 - weight) * original + weight * local
    elif recipe.mode == "log":
        result[mask] = softmax((1 - weight) * np.log(original.clip(1e-12)) +
                               weight * np.log(local), axis=1)
    elif recipe.mode == "subtype":
        mass = original[:, :2].sum(1)
        raw_odds = np.log(original[:, 1].clip(1e-12) / original[:, 0].clip(1e-12))
        memory_odds = np.log(local[:, 1] / local[:, 0])
        p = expit((1 - weight) * raw_odds + weight * memory_odds)
        result[mask] = np.column_stack((mass * (1 - p), mass * p, original[:, 2]))
    else:
        raise ValueError(recipe.mode)
    return result


def fit_weight(base, neighbor, labels, recipe):
    mask = base.max(1) < recipe.threshold
    index = np.arange(len(labels)), labels

    def objective(alpha):
        consensus = corrected(base, neighbor, alpha, recipe)[index]
        nll = np.log(consensus[mask].clip(1e-12))
        return -nll.mean() + 0.12 * alpha**2

    fitted = minimize_scalar(objective, method="bounded", bounds=(0, 0.55))
    if not fitted.success:
        raise ValueError(fitted.message)
    return float(fitted.x)


def cases():
    for family in ("deep", "middle", "joint"):
        for k in (7, 21, 51):
            for base in ("single", "round1"):
                for mode in ("mean", "log", "subtype"):
                    yield f"{family}_{k}_{base}_{mode}", Memory(family, k, base, mode, 0.995)
    for family in ("deep", "joint"):
        for mode in ("log", "subtype"):
            yield f"{family}_21_round1_{mode}_unbalanced", Memory(family, 21, "round1", mode, 0.995, False)


def source_probabilities(data, archived):
    single = softmax(ordered(data, ("raw",))[:, 0], axis=-1)
    blend, count = fuse(ordered(data, ROTATION), Fusion(ROTATION), np.array(archived["view_weights"]))
    return {"single": (single, 1.), "round1": (apply_subtype(blend, archived["subtype_parameters"]), count)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding_bank", type=Path)
    parser.add_argument("view_bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {x["seed"]: x for x in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    recipes = dict(cases())
    all_rows = []
    for seed in SEEDS:
        train = read_bank(args.embedding_bank, seed, "train")
        embeddings = {s:read_bank(args.embedding_bank, seed, s) for s in ("val", "test")}
        views = {s:read_bank(args.view_bank, seed, s) for s in embeddings}
        for split, bank in views.items():
            if (not np.array_equal(bank["paths"], embeddings[split]["paths"]) or
                    not np.array_equal(bank["labels"], embeddings[split]["labels"]) or
                    set(train["paths"]) & set(bank["paths"])):
                raise ValueError(f"Unmatched or overlapping paths for seed {seed} {split}")
            digests = [x["metadata"]["checkpoint_sha256"] for x in (train, bank, embeddings[split])]
            if len(set(digests + [archived[seed]["checkpoint_sha256"]])) != 1:
                raise ValueError(f"Checkpoint mismatch for seed {seed} {split}")
        probs = {s:source_probabilities(bank, archived[seed]) for s, bank in views.items()}
        scores = {(split, name):similarities(train, bank, name)
                  for split, bank in embeddings.items() for name in ("deep", "middle", "joint")}
        votes = {}
        for label, recipe in recipes.items():
            neighbors = {}
            for s in views:
                key = s, recipe.embedding, recipe.neighbors, recipe.balanced
                if key not in votes:
                    votes[key] = vote(scores[key[:2]], train["labels"], recipe.neighbors, recipe.balanced)
                neighbors[s] = votes[key]
            alpha = fit_weight(probs["val"][recipe.base][0], neighbors["val"], views["val"]["labels"], recipe)
            params = {"alpha": alpha, "train_sha256": train["sha256"], "val_sha256": views["val"]["sha256"]}
            for s, view_bank in views.items():
                base, count = probs[s][recipe.base]
                output = corrected(base, neighbors[s], alpha, recipe)
                stat = save_case(args.output/label/f"seed{seed}"/s, view_bank, output, recipe, params, count)
                all_rows.append(dict(recipe=label, seed=seed, split=s, **stat))
    write_ranking(args.output, all_rows)


if __name__ == "__main__":
    main()

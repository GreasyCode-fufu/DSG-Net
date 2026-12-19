"""Diagnose whether the useful OCA neighborhood is local, axis-normalized, or lesion-only."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.decomposition import PCA

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight, source_probabilities, standardized, unit_rows
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class LocalMemory:
    embedding: str
    neighbors: int
    library: str
    metric: str
    bandwidth: str
    mode: str = "subtype"
    threshold: float = 0.995


def embedding_arrays(train, evaluations, embedding, metric, seed):
    table = feature_bank(train, embedding)
    standardized_data = {s:standardized(table, feature_bank(b, embedding)) for s, b in evaluations.items()}
    if metric == "cosine":
        return standardized_data
    source = standardized_data["val"][0]
    pca = PCA(n_components=64, svd_solver="randomized", random_state=seed)
    pca.fit(source)
    # Partial whitening keeps dominant signal while limiting scale differences between components.
    scale = pca.singular_values_.clip(1e-6)**0.35
    encoded = unit_rows(pca.transform(source) / scale)
    return {s:(encoded, unit_rows(pca.transform(probe) / scale))
            for s, (_, probe) in standardized_data.items()}


def local_votes(reference, probe, labels, recipe):
    if recipe.library == "lesion":
        lesion = labels < 2
        reference, labels = reference[lesion], labels[lesion]
    return votes_from_similarity(probe @ reference.T, labels, recipe)


def votes_from_similarity(similarity, labels, recipe):
    k = recipe.neighbors
    selected = np.argpartition(-similarity, k-1, axis=1)[:, :k]
    score = np.take_along_axis(similarity, selected, axis=1)
    labels_here = labels[selected]
    if recipe.bandwidth == "adaptive":
        temp = np.clip((score.max(1, keepdims=True) - score.min(1, keepdims=True)) * 0.5, 0.012, 0.08)
    else:
        temp = 0.035
    weight = softmax(score / temp, axis=1) / np.sqrt(np.bincount(labels)[labels_here])
    counts = (weight[..., None] * (labels_here[..., None] == np.arange(3))).sum(1)
    counts /= counts.sum(1, keepdims=True)
    return 0.98 * counts + 0.02 / 3


def cases():
    for embedding in ("mean", "spread", "middle"):
        for lib in ("all", "lesion"):
            for bandwidth in ("fixed", "adaptive"):
                for neighbors in (12, 21, 36):
                    yield f"{embedding}_{lib}_{bandwidth}_{neighbors}", LocalMemory(
                        embedding, neighbors, lib, "cosine", bandwidth
                    )
        for lib in ("all", "lesion"):
            for bandwidth in ("fixed", "adaptive"):
                yield f"{embedding}_{lib}_{bandwidth}_pca", LocalMemory(
                    embedding, 21, lib, "pca", bandwidth
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    historical = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(args.embeddings, seed, "train")
        banks = {s:read_bank(args.embeddings, seed, s) for s in ("val", "test")}
        views = {s:read_bank(args.views, seed, s) for s in banks}
        metadata = historical[seed]
        for s in banks:
            if not np.array_equal(banks[s]["paths"], views[s]["paths"]) or set(train["paths"]) & set(banks[s]["paths"]):
                raise ValueError(f"Mismatched {s} samples for {seed}")
        if {b["metadata"]["checkpoint_sha256"] for b in [train, *banks.values(), *views.values()]} != {
            metadata["checkpoint_sha256"]
        }:
            raise ValueError("Mismatched checkpoint")
        base = {s:source_probabilities(v, metadata)["round1"] for s, v in views.items()}
        spaces = {}
        for name, recipe in cases():
            key = recipe.embedding, recipe.metric
            if key not in spaces:
                spaces[key] = embedding_arrays(train, banks, *key, seed)
            reference = spaces[key]
            neighbor = {s:local_votes(*vectors, train["labels"], recipe) for s, vectors in reference.items()}
            alpha = fit_weight(base["val"][0], neighbor["val"], views["val"]["labels"], recipe)
            fitted = dict(alpha=alpha, train_sha256=train["sha256"], embedding_val_sha256=banks["val"]["sha256"])
            for s, bank in views.items():
                p, count = base[s]
                prediction = corrected(p, neighbor[s], alpha, recipe)
                stats = save_case(args.output/name/f"seed{seed}"/s, bank, prediction, recipe, fitted, count)
                rows.append(dict(recipe=name, seed=seed, split=s, **stats))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

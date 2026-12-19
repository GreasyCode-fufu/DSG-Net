"""Compare coarse and fine-stratified compressed OCA lesion galleries."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight, source_probabilities, standardized, unit_rows
from dsg_round2_probe import feature_bank
from dsg_round2_views import SEEDS
from train_cle_fair import _subtype_of


@dataclass(frozen=True)
class Prototype:
    clustering: str
    centers: int
    neighbors: int
    weighting: str
    mode: str
    threshold: float = 0.995


def fit_prototypes(vectors, labels, partition, count, seed):
    centers, targets, supports = [], [], []
    for label in np.unique(partition):
        assignment = partition == label
        data = vectors[assignment]
        coarse = np.unique(labels[assignment])
        if len(coarse) != 1:
            raise ValueError("A pathology subtype maps to multiple training labels")
        fitted = KMeans(n_clusters=count, n_init=5, random_state=seed).fit(data)
        centers.extend(fitted.cluster_centers_)
        targets.extend([coarse.item()] * count)
        supports.extend(np.bincount(fitted.labels_, minlength=count))
    return unit_rows(np.array(centers)), np.array(targets), np.array(supports)


def prototype_votes(query, gallery, recipe):
    reference, labels, sizes = gallery
    score = query @ reference.T
    k = recipe.neighbors
    index = np.argpartition(-score, k-1, axis=1)[:, :k]
    similarity = np.take_along_axis(score, index, axis=1)
    y = labels[index]
    bandwidth = np.clip((similarity.max(1, keepdims=True)-similarity.min(1, keepdims=True)) * 0.5,
                        0.012, 0.08)
    weights = softmax(similarity / bandwidth, axis=1)
    if recipe.weighting == "sqrt_support":
        weights *= np.sqrt(sizes[index])
    p = (weights[..., None] * (y[..., None] == np.arange(3))).sum(1)
    p /= p.sum(1, keepdims=True)
    return 0.98 * p + 0.02 / 3


def configs():
    for partition in ("coarse", "subtype"):
        for centers in (8, 16, 32):
            for neighbors in (5, 11):
                for weights in ("uniform", "sqrt_support"):
                    for mode in ("log", "subtype"):
                        name = f"{partition}_{centers}_{neighbors}_{weights}_{mode}"
                        yield name, Prototype(partition, centers, neighbors, weights, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archive = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(args.embeddings, seed, "train")
        embeddings = {s:read_bank(args.embeddings, seed, s) for s in ("val", "test")}
        views = {s:read_bank(args.views, seed, s) for s in embeddings}
        for s in views:
            if not np.array_equal(embeddings[s]["paths"], views[s]["paths"]) or set(train["paths"]) & set(views[s]["paths"]):
                raise ValueError("Different query split or overlapping gallery")
        saved = archive[seed]
        if {b["metadata"]["checkpoint_sha256"] for b in (train, *embeddings.values(), *views.values())} != {
            saved["checkpoint_sha256"]
        }:
            raise ValueError("Checkpoint mismatch")
        base = {s:source_probabilities(bank, saved)["round1"] for s, bank in views.items()}
        table = feature_bank(train, "mean")
        features = {s:standardized(table, feature_bank(query, "mean")) for s, query in embeddings.items()}
        lesion = train["labels"] < 2
        coarse = train["labels"][lesion]
        fine = np.array([_subtype_of(path) for path in train["paths"][lesion]])
        if len(np.unique(fine)) != 4 or min(fine) < 0:
            raise ValueError("Expected four training lesion subtypes")
        gallery, memory = {}, {}
        for name, recipe in configs():
            key = recipe.clustering, recipe.centers
            if key not in gallery:
                partition = coarse if recipe.clustering == "coarse" else fine
                gallery[key] = fit_prototypes(features["val"][0][lesion], coarse, partition,
                                              recipe.centers, seed)
            vote_key = (*key, recipe.neighbors, recipe.weighting)
            if vote_key not in memory:
                memory[vote_key] = {s:prototype_votes(probe, gallery[key], recipe)
                                    for s, (_, probe) in features.items()}
            neighbor = memory[vote_key]
            alpha = fit_weight(base["val"][0], neighbor["val"], views["val"]["labels"], recipe)
            params = dict(alpha=alpha, seed=seed, train_sha256=train["sha256"],
                          gallery_size=len(gallery[key][1]))
            for s, bank in views.items():
                p, count = base[s]
                probability = corrected(p, neighbor[s], alpha, recipe)
                score = save_case(args.output/name/f"seed{seed}"/s, bank, probability, recipe, params, count)
                rows.append(dict(recipe=name, seed=seed, split=s, **score))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

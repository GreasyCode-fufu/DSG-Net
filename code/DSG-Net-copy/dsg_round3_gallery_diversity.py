"""Reduce repeated or unstable training evidence in the DSG lesion gallery."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.cluster import MiniBatchKMeans

from dsg_round2_fusion import save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import tensors
from dsg_round2_views import SEEDS
from dsg_round3_graph import Graph, indices, inputs, rerank, train_graph


@dataclass(frozen=True)
class Diversity:
    mode: str
    strength: float
    graph: str
    neighbors: int = 36
    bandwidth: str = "adaptive"


def gallery_properties(reference, labels, views, seed):
    similarity = reference @ reference.T
    np.fill_diagonal(similarity, -np.inf)
    near = indices(similarity, 30)
    score = np.take_along_axis(similarity, near, axis=1)
    weight = softmax(score / 0.065, axis=1)
    borrowed = (weight * labels[near]).sum(1)
    original = views[:, :1]
    stability = (original * views).sum(2)
    normalization = np.linalg.norm(original, axis=2) * np.linalg.norm(views, axis=2)
    agreement = (stability / normalization.clip(1e-8)).mean(1)
    clusters = MiniBatchKMeans(n_clusters=96, n_init=4, batch_size=128,
                               random_state=seed).fit_predict(reference)
    return borrowed, agreement, clusters


def vote(scores, labels, properties, recipe):
    borrowed, agreement, clusters = properties
    index = indices(scores, recipe.neighbors)
    values = np.take_along_axis(scores, index, axis=1)
    group = labels[index]
    temperature = np.clip((values.max(1, keepdims=True) - values.min(1, keepdims=True)) * 0.5,
                          0.012, 0.08)
    weight = softmax(values / temperature, axis=1) / np.sqrt(np.bincount(labels)[group])
    if recipe.mode == "cluster":
        identity = clusters[index]
        same_neighborhood = (identity[:, :, None] == identity[:, None, :])
        repeated = (same_neighborhood * (group[:, :, None] == group[:, None, :])).sum(2)
        weight /= repeated ** recipe.strength
        label = group
    elif recipe.mode == "stability":
        reliability = ((agreement[index] - 0.6) / 0.4).clip(0.1, 1.)
        weight *= reliability ** recipe.strength
        label = group
    elif recipe.mode == "purity":
        consistent = np.where(group == 1, borrowed[index], 1 - borrowed[index])
        weight *= (0.4 + 0.6 * consistent) ** recipe.strength
        label = group
    else:
        label = (1 - recipe.strength) * group + recipe.strength * borrowed[index]
    fraction = (weight * label).sum(1) / weight.sum(1)
    return 0.98 * np.column_stack((1 - fraction, fraction, np.zeros(len(fraction)))) + 0.02 / 3


def cases():
    for mode, strengths in (("cluster", (0.25, 0.5, 0.75)), ("stability", (0.5, 1.0, 1.5)),
                            ("purity", (0.5, 1.0, 1.5)), ("clamped", (0.05, 0.15, 0.30))):
        for strength in strengths:
            for graph in ("cosine", "reciprocal"):
                alias = f"{mode}_{strength:g}_{graph}"
                yield alias, Diversity(mode, strength, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train, banks, reference, labels, similarities, base = inputs(args.bank_root, seed, history[seed])
        lesion = train["labels"] < 2
        props = gallery_properties(reference, labels, tensors(train)[lesion], seed)
        context = train_graph(reference, 48)
        reciprocal = {s:rerank(x, context, Graph("reciprocal", 48, 0.035, "fixed"))
                      for s, x in similarities.items()}
        if not np.allclose(votes_from_similarity(similarities["val"], labels,
                                                 Diversity("cluster", 0., "cosine")),
                           vote(similarities["val"], labels, props, Diversity("cluster", 0., "cosine"))):
            raise ValueError("Reference gallery check failed")
        for name, recipe in cases():
            similarities_here = similarities if recipe.graph == "cosine" else reciprocal
            neighbors = {s:vote(x, labels, props, recipe) for s, x in similarities_here.items()}
            gate = Gate("overall", 0.995, "fixed")
            alpha = fit(base["val"][0], neighbors["val"], banks["val"]["labels"], gate)
            for split, bank in banks.items():
                p, count = base[split]
                output, _ = apply(p, neighbors[split], alpha, gate)
                meta = dict(trust=alpha.tolist(), train_sha256=train["sha256"],
                            train_leave_one_out=True)
                metric = save_case(args.output / name / f"seed{seed}" / split, bank,
                                   output, recipe, meta, count)
                rows.append(dict(recipe=name, seed=seed, split=split, **metric))
        print("PASS gallery", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

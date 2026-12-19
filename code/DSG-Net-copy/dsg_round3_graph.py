"""Compare train-only local scaling and reciprocal graph retrieval on OCA features."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities, standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import gallery, query, tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Graph:
    method: str
    graph_k: int
    strength: float
    trust: str
    neighbors: int = 36
    bandwidth: str = "adaptive"


def indices(values, k):
    return np.argpartition(-values, k - 1, axis=1)[:, :k]


def train_graph(reference, size):
    similarity = reference @ reference.T
    np.fill_diagonal(similarity, -np.inf)
    neighbors = indices(similarity, size)
    matched = np.take_along_axis(similarity, neighbors, axis=1)
    count = len(reference)
    row = np.repeat(np.arange(count), size)
    indicator = csr_matrix((np.ones(len(row)), (row, neighbors.ravel())), (count, count))
    return matched.mean(1), matched.min(1), indicator


def rerank(similarity, context, recipe):
    if recipe.method == "cosine":
        return similarity
    average, weakest, neighbors = context
    if recipe.method == "density":
        return similarity - recipe.strength * average
    shortlist = indices(similarity, recipe.graph_k)
    selected = np.take_along_axis(similarity, shortlist, axis=1)
    back = selected >= weakest[shortlist]
    if recipe.method == "reciprocal":
        bonus = np.where(similarity >= weakest, recipe.strength, 0.0)
        return similarity + bonus
    values = back.astype(np.float64) + 0.25
    channels = similarity.shape[1]
    encodings = csr_matrix((values.ravel(), (np.repeat(np.arange(len(similarity)), recipe.graph_k),
                                             shortlist.ravel())), (len(similarity), channels))
    joint = (encodings @ neighbors.T).toarray()
    normalizer = values.sum(1)[:, None] + recipe.graph_k - joint
    overlap = joint / normalizer
    return similarity + recipe.strength * overlap


def cases():
    yield "cosine_control", Graph("cosine", 24, 0., "fixed")
    for size in (12, 24, 48):
        for name, values in (("density", (0.20, 0.45)), ("reciprocal", (0.015, 0.035)),
                             ("context", (0.10, 0.25))):
            for strength in values:
                yield f"{name}_{size}_{strength:g}", Graph(name, size, strength, "fixed")
    for name in ("density", "reciprocal", "context"):
        g = {"density": 0.30, "reciprocal": 0.025, "context": 0.18}[name]
        yield f"{name}_24_{g:g}_adaptive", Graph(name, 24, g, "adaptive")


def inputs(root, seed, historical):
    train = read_bank(root / "multiview_embeddings", seed, "train")
    data = {s:read_bank(root / "multiview_embeddings", seed, s) for s in ("val","test")}
    old = {s:read_bank(root / "original", seed, s) for s in data}
    digest = historical["checkpoint_sha256"]
    if {b["metadata"]["checkpoint_sha256"] for b in (train, *data.values(), *old.values())} != {digest}:
        raise ValueError("Gallery and queries must have an identical checkpoint for the current seed")
    for s, bank in data.items():
        if (not np.array_equal(bank["paths"], old[s]["paths"])
                or not np.array_equal(bank["labels"], old[s]["labels"])
                or set(bank["paths"]) & set(train["paths"])):
            raise ValueError("Duplicate or mismatched query/gallery split")
    weights = np.array(historical["view_weights"])
    descriptors = gallery(tensors(train), "weighted", weights)
    lesion = train["labels"] < 2
    ref = None
    similarities = {}
    for s, bank in data.items():
        query_desc = query(tensors(bank), "views", weights, old[s])
        full, probe = standardized(descriptors, query_desc)
        ref = full[lesion]
        similarities[s] = probe @ ref.T
    baseline = {s:source_probabilities(b, historical)["round1"] for s, b in old.items()}
    return train, old, ref, train["labels"][lesion], similarities, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train, banks, reference, truth, similarity, baseline = inputs(args.bank_root, seed, history[seed])
        contexts = {}
        for name, recipe in cases():
            if recipe.graph_k not in contexts:
                contexts[recipe.graph_k] = train_graph(reference, recipe.graph_k)
            context = contexts[recipe.graph_k]
            votes = {s:votes_from_similarity(rerank(value, context, recipe), truth, recipe)
                     for s,value in similarity.items()}
            gate = Gate("overall", 0.995, recipe.trust)
            alpha = fit(baseline["val"][0], votes["val"], banks["val"]["labels"], gate)
            for s, bank in banks.items():
                base, views = baseline[s]
                probabilities, changed = apply(base, votes[s], alpha, gate)
                meta = dict(trust=alpha.tolist(), adjusted_fraction=float(changed.mean()),
                            train_sha256=train["sha256"], independent_queries=True)
                metrics = save_case(args.output/name/f"seed{seed}"/s, bank, probabilities, recipe, meta, views)
                rows.append(dict(recipe=name, seed=seed, split=s, **metrics))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

"""Rerank shortlisted DSG gallery cases by local OCA patch correspondence."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round3_graph import inputs, train_graph, rerank, Graph


@dataclass(frozen=True)
class Patch:
    transport: str
    temperature: float
    mixing: float
    backbone: str
    neighbors: int = 36
    bandwidth: str = "adaptive"


def patch_vectors(patch_train, query_patches):
    channels = patch_train.shape[-1]
    train, probe = standardized(patch_train.reshape(-1, channels), query_patches.reshape(-1, channels))
    return train.reshape(patch_train.shape).astype(np.float32), probe.reshape(query_patches.shape).astype(np.float32)


def transport(matches, eps, method):
    positions = matches.shape[-1]
    if method == "chamfer":
        return 0.5 * (matches.max(-1).mean(-1) + matches.max(-2).mean(-1))
    if method == "cross":
        a = matches.mean(-1).clip(0) + 0.12
        b = matches.mean(-2).clip(0) + 0.12
        a = a / a.sum(-1, keepdims=True)
        b = b / b.sum(-1, keepdims=True)
    else:
        a = b = np.full(matches.shape[:-1], 1. / positions, dtype=np.float32)
    matrix = np.exp((matches - matches.max(axis=(-2, -1), keepdims=True)) / eps).clip(1e-12)
    right = np.ones_like(b)
    for _ in range(22):
        left = a / (matrix * right[..., None, :]).sum(-1).clip(1e-12)
        right = b / (matrix * left[..., :, None]).sum(-2).clip(1e-12)
    weights = left[..., :, None] * matrix * right[..., None, :]
    return (weights * matches).sum((-2, -1))


def local_scores(train, query, global_scores, method, eps):
    neighbors = np.argpartition(-global_scores, 63, axis=1)[:, :64]
    result = []
    for start in range(0, len(query), 16):
        start_and_end = slice(start, start + 16)
        samples = train[neighbors[start_and_end]]
        geometry = np.einsum("nqc,nkrc->nkqr", query[start_and_end], samples, optimize=True)
        result.append(transport(geometry, eps, method))
    return neighbors, np.concatenate(result)


def rerank_neighbors(global_scores, patches, mixing):
    neighbors, scores = patches
    selected = np.take_along_axis(global_scores, neighbors, axis=1)
    # Center the local evidence around the query so distant cases enter only via global similarity.
    adjusted = global_scores.copy()
    correction = mixing * (scores - scores.mean(1, keepdims=True))
    np.put_along_axis(adjusted, neighbors, selected + correction, axis=1)
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {r["seed"]: r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        anchor = archived[seed]
        train, banks, reference, truth, similarity, base = inputs(args.bank_root, seed, anchor)
        patch_train = read_bank(args.patches, seed, "train")
        patches = {s:read_bank(args.patches, seed, s) for s in banks}
        for a, b in ((train, patch_train), *((banks[s], patches[s]) for s in banks)):
            if (b["metadata"]["checkpoint_sha256"] != anchor["checkpoint_sha256"]
                    or b["metadata"].get("patch_grid") != 4 or b["tiles"].shape[1] != 16
                    or not np.array_equal(a["paths"], b["paths"])
                    or not np.array_equal(a["labels"], b["labels"])):
                raise ValueError("OCA patch inputs do not match the existing split")
        lesion = train["labels"] < 2
        descriptors = {s:patch_vectors(patch_train["tiles"], bank["tiles"]) for s, bank in patches.items()}
        context = train_graph(reference, 48)
        reciprocal = {s:rerank(x, context, Graph("reciprocal", 48, 0.035, "fixed"))
                      for s, x in similarity.items()}
        for method, eps in (("chamfer", 0.0), ("uniform", 0.07), ("cross", 0.07), ("cross", 0.14)):
            matching = {s:local_scores(ref[lesion], probes, similarity[s], method, eps)
                        for s, (ref, probes) in descriptors.items()}
            for name, distance in (("cosine", similarity), ("reciprocal", reciprocal)):
                for weight in (0.15, 0.3, 0.55):
                    recipe = Patch(method, eps, weight, name)
                    alias = f"{name}_{method}_{eps:g}_{weight:g}"
                    votes = {s:votes_from_similarity(rerank_neighbors(distance[s], matching[s], weight),
                                                     truth, recipe) for s in banks}
                    gate = Gate("overall", 0.995, "fixed")
                    alpha = fit(base["val"][0], votes["val"], banks["val"]["labels"], gate)
                    for s, bank in banks.items():
                        p, count = base[s]
                        estimate, mask = apply(p, votes[s], alpha, gate)
                        meta = dict(trust=alpha.tolist(), query_patch_sha256=patches[s]["sha256"],
                                    gallery_patch_sha256=patch_train["sha256"], train_sha256=train["sha256"],
                                    adjusted_fraction=float(mask.mean()))
                        score = save_case(args.output / alias / f"seed{seed}" / s, bank, estimate,
                                          recipe, meta, count)
                        rows.append(dict(recipe=alias, seed=seed, split=s, **score))
        print("PASS", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

"""Estimate paired class operating points across the three DSG validation replicas."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS
from dsg_round3_graph import Graph, inputs, rerank, train_graph
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory_gate import Gate, apply, fit


@dataclass(frozen=True)
class OperatingPoint:
    evidence: str
    objective: str
    shrinkage: float
    scope: str
    width: float


def adjust(p, parameters, width):
    logp = np.log(p.clip(1e-12))
    strongest = np.sort(logp, axis=1)
    gap = strongest[:, -1] - strongest[:, -2]
    shoulder = np.exp(-gap / width)
    subtype, normal = parameters
    offset = np.array([-subtype * 0.5, subtype * 0.5, normal])
    result = softmax(logp + shoulder[:, None] * offset, axis=1)
    return result


def score(p, labels, objective):
    if objective == "hard":
        pairs = labels * 3 + p.argmax(1)
        counts = np.bincount(pairs, minlength=9).reshape(3, 3)
        return np.mean(2 * counts.diagonal() / (counts.sum(0) + counts.sum(1)))
    # A tempered distribution supplies gradients near changes of the three-way decision.
    softened = softmax(np.log(p.clip(1e-12)) / 0.32, axis=1)
    matrix = np.eye(3)[labels].T @ softened
    return np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)))


def solve(data, recipe, anchor, span):
    values = np.linspace(-span, span, 15)
    tested = ((anchor + [first, second]) for first in values for second in values)

    def objective(parameters):
        scores = [score(adjust(p, parameters, recipe.width), y, recipe.objective) for p, y in data]
        return np.mean(scores) - recipe.shrinkage * np.square(parameters - anchor).sum()

    return max(tested, key=objective)


def recipes():
    for evidence in ("cosine", "reciprocal"):
        for objective in ("hard", "soft"):
            for reg in (0.003, 0.015):
                for scope in ("shared", "partial_pool"):
                    for width in (0.65, 1.8):
                        name = f"{evidence}_{objective}_{reg:g}_{scope}_{width:g}"
                        yield name, OperatingPoint(evidence, objective, reg, scope, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]: r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    sets = {}
    for seed in SEEDS:
        train, banks, reference, truth, similarity, baseline = inputs(args.bank_root, seed, history[seed])
        neighbors = {}
        for name, spec in (("cosine", Graph("cosine", 48, 0., "fixed")),
                           ("reciprocal", Graph("reciprocal", 48, 0.035, "fixed"))):
            context = train_graph(reference, spec.graph_k)
            votes = {s: votes_from_similarity(rerank(x, context, spec), truth, spec)
                     for s, x in similarity.items()}
            gate = Gate("overall", 0.995, spec.trust)
            alpha = fit(baseline["val"][0], votes["val"], banks["val"]["labels"], gate)
            neighbors[name] = dict(alpha=alpha.tolist(), p={s:apply(x[0], votes[s], alpha, gate)[0]
                                                         for s, x in baseline.items()})
        sets[seed] = (banks, baseline, neighbors, train["sha256"])
    rows = []
    for name, recipe in recipes():
        validations = [(sets[seed][2][recipe.evidence]["p"]["val"], sets[seed][0]["val"]["labels"])
                       for seed in SEEDS]
        shared = solve(validations, recipe, np.zeros(2), 0.56)
        for index, seed in enumerate(SEEDS):
            banks, baseline, candidates, digest = sets[seed]
            entry = candidates[recipe.evidence]
            parameters = shared
            if recipe.scope == "partial_pool":
                parameters = solve([validations[index]], recipe, shared, 0.21)
            for s, bank in banks.items():
                prediction = adjust(entry["p"][s], parameters, recipe.width)
                meta = dict(operating_point=parameters.tolist(), shared=shared.tolist(),
                            subtype_trust=entry["alpha"], train_sha256=digest)
                result = save_case(args.output / name / f"seed{seed}" / s, bank, prediction,
                                   recipe, meta, baseline[s][1])
                rows.append(dict(recipe=name, seed=seed, split=s, **result))
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

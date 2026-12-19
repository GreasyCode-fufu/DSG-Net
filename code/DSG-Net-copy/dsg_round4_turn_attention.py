"""Couple right-angle DSG views to train-only feature agreement."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, ordered, read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round4_paired_policy import TURNS, pool, read_inputs


@dataclass(frozen=True)
class Attention:
    pooling: str
    credibility: str
    channel: str
    threshold: float
    feature_factor: float
    neighbors: int = 36
    bandwidth: str = "adaptive"


def prototype_votes(train, reference, x, labels, recipe):
    _, queries = standardized(train, x.reshape(-1, x.shape[-1]))
    p = votes_from_similarity(queries @ reference.T, labels, recipe)
    return p.reshape(len(x), x.shape[1], -1)


def collect(bank, target, train, labels, weight):
    x = softmax(ordered(bank, ROTATION), axis=2)
    z = pool(bank, ROTATION)
    route = x[:, 0].max(1) < 0.995
    p = np.where(route[:, None], np.einsum("nvc,v->nc", x, weight), x[:, 0])
    z = np.where(route[:, None], np.einsum("nvc,v->nc", z, weight), z[:, 0])
    turns = softmax(ordered(target, TURNS), axis=2)
    feature = pool(target, TURNS)
    reference, _ = standardized(train, train)
    local = prototype_votes(train, reference, feature, labels, Attention("", "", "", 0., 0.))
    return dict(p=p, z=z, turns=turns, feature=feature, local=local, previous=route)


def view_outputs(array, recipe):
    p = array["turns"]
    if recipe.pooling == "uniform":
        weights = np.asarray([0.5, 0.5])
        weights = np.broadcast_to(weights, p.shape[:2])
    elif recipe.pooling == "confidence":
        entropy = -(p * np.log(p.clip(1e-12))).sum(2)
        weights = softmax(-1.8 * entropy, axis=1)
    else:
        agreements = (array["local"] * p).sum(2)
        weights = softmax(4. * agreements, axis=1)
    confidence = np.ones(len(p))
    if recipe.credibility == "corroborated":
        confidence = np.where(p[:, 0].argmax(1) == p[:, 1].argmax(1), 1., 0.35)
    return (np.einsum("nv,nvc->nc", weights, p),
            np.einsum("nv,nvc->nc", weights, array["feature"]), confidence)


def fuse(p, q, z, alt, selected, amount, confidence, recipe):
    result = p.copy()
    vec = z.copy()
    fraction = amount * confidence[selected, None]
    predicted = p[selected]
    proposed = q[selected]
    if recipe.channel == "subtype":
        lesion = predicted[:, :2].sum(1, keepdims=True)
        revised = proposed[:, :2] / proposed[:, :2].sum(1, keepdims=True)
        result[selected, :2] = (1 - fraction) * predicted[:, :2] + fraction * lesion * revised
    else:
        result[selected] = (1 - fraction) * predicted + fraction * proposed
    feature_share = (recipe.feature_factor * fraction).clip(0, 0.8)
    vec[selected] = z[selected] * (1 - feature_share) + alt[selected] * feature_share
    return result, vec


def fit_view(p, q, z, alt, select, confidence, recipe, calibration, labels):
    index = np.flatnonzero(select), labels[select]
    if not select.any():
        return 0.

    def objective(alpha):
        result, _ = fuse(p, q, z, alt, select, alpha, confidence, recipe)
        class_prob = apply_subtype(result, calibration)[index]
        return -np.log(class_prob.clip(1e-12)).mean() + 0.12 * alpha**2

    outcome = minimize_scalar(objective, bounds=(0., 0.5), method="bounded")
    if not outcome.success:
        raise ValueError(outcome.message)
    return float(outcome.x) if outcome.x > 1e-4 else 0.0


def cases():
    for pool_name in ("uniform", "confidence", "gallery"):
        for confidence in ("all", "corroborated"):
            for channel in ("whole", "subtype"):
                for threshold in (0.94, 0.97, 0.985):
                    for feature in (0., 0.5, 1., 1.5):
                        name = f"{pool_name}_{confidence}_{channel}_{threshold:g}_feature{feature:g}"
                        yield name, Attention(pool_name, confidence, channel, threshold, feature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/round2/multiview_embeddings"))
    parser.add_argument("--extra", type=Path, default=Path("runs/round3/orthogonal_cache"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        ref, examples, turns = read_inputs(args.root, args.root, args.extra, seed)
        settings = records[seed]
        if ref["metadata"]["checkpoint_sha256"] != settings["checkpoint_sha256"]:
            raise ValueError("Original DSG checkpoint changed")
        weights = np.array(settings["view_weights"])
        descriptors = np.einsum("nvc,v->nc", pool(ref, ROTATION), weights)
        labels = ref["labels"]
        lesion = labels < 2
        inputs = {s:collect(b, turns[s], descriptors, labels, weights) for s,b in examples.items()}
        calibration = settings["subtype_parameters"]
        for name, recipe in cases():
            selected = {s:v["p"].max(1) < recipe.threshold for s,v in inputs.items()}
            auxiliary = {s:view_outputs(v, recipe) for s,v in inputs.items()}
            p, z = inputs["val"]["p"], inputs["val"]["z"]
            q, alt, reliable = auxiliary["val"]
            share = fit_view(p, q, z, alt, selected["val"], reliable, recipe,
                             calibration, examples["val"]["labels"])
            blend, all_votes = {}, {}
            for s, v in inputs.items():
                q, alt, reliable = auxiliary[s]
                natural, vec = fuse(v["p"], q, v["z"], alt, selected[s], share, reliable, recipe)
                blend[s] = apply_subtype(natural, calibration)
                train, query = standardized(descriptors, vec)
                all_votes[s] = votes_from_similarity(query @ train[lesion].T, labels[lesion], recipe)
            gate = Gate("overall", 0.995, "fixed")
            trust = fit(blend["val"], all_votes["val"], examples["val"]["labels"], gate)
            for s, b in examples.items():
                outcome, _ = apply(blend[s], all_votes[s], trust, gate)
                view_count = 1 + (3 * inputs[s]["previous"].mean() + 2 * selected[s].mean() * bool(share))
                params = dict(share=share, trust=trust.tolist(), train_sha256=ref["sha256"],
                              alternate_sha256=turns[s]["sha256"])
                stats = save_case(args.output / name / f"seed{seed}" / s, b, outcome, recipe, params, view_count)
                rows.append(dict(recipe=name, seed=seed, split=s, **stats))
        print("PASS turn attention", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

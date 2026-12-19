"""Shrink orthogonal-view trust toward evidence shared across validation seeds."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from dsg_round2_fusion import ROTATION, apply_subtype, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round3_orthogonal import mix
from dsg_round4_paired_policy import Neighbors, pool, read_inputs, rough_outputs


@dataclass(frozen=True)
class Pooled:
    confidence: float
    penalty: float
    objective: str
    evidence: str


def fit_shares(contexts, recipe):
    def weighted_loss(conf, mode, probability, target, anchor):
        use = anchor.max(1) < conf
        losses = -np.log(probability[np.arange(len(target)), target].clip(1e-12))[use]
        sample_weights = None
        if mode == "balanced":
            sample_weights = 1. / np.sqrt(np.bincount(target)[target[use]])
        return np.average(losses, weights=sample_weights) if use.any() else 0.

    def objective(parameters):
        center = parameters[0]
        shares = parameters[1:]
        parts = []
        for seed, share in zip(SEEDS, shares, strict=True):
            source, example, calibration, _ = contexts[seed]
            x = source["val"]
            gate = x["p"].max(1) < recipe.confidence
            corrected = apply_subtype(mix(x["p"], x["turn_probability"], gate, share), calibration)
            parts.append(weighted_loss(recipe.confidence, recipe.objective, corrected,
                                       example["val"]["labels"], x["p"]))
        return (np.mean(parts) + 0.12 * np.square(shares).mean()
                + recipe.penalty * np.square(shares-center).mean())

    result = minimize(objective, np.full(4, 0.1), bounds=[(0.,0.5)] * 4, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x[0], np.where(result.x[1:] > 1e-4, result.x[1:], 0.)


def candidates():
    for confidence in (0.94, 0.97, 0.985):
        for strength in (0., 0.12, 0.6, 2.0):
            for loss in ("natural", "balanced"):
                for evidence in ("both", "feature"):
                    name = f"pooled_{confidence:g}_{strength:g}_{loss}_{evidence}"
                    yield name, Pooled(confidence, strength, loss, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path("runs/round2/multiview_embeddings")
    settings = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    shared = {}
    ref, truth = {}, {}
    for seed in SEEDS:
        gallery, banks, alternatives = read_inputs(root, root, Path("runs/round3/orthogonal_cache"), seed)
        params = settings[seed]
        if params["checkpoint_sha256"] != gallery["metadata"]["checkpoint_sha256"]:
            raise ValueError("Archives point to different DSG weights")
        weight = np.asarray(params["view_weights"])
        outputs = {s:rough_outputs(b, alternatives[s], weight) for s,b in banks.items()}
        encoded = np.einsum("nvc,v->nc", pool(gallery, ROTATION), weight)
        shared[seed] = outputs, banks, params["subtype_parameters"], encoded
        ref[seed] = gallery["sha256"]
        truth[seed] = gallery["labels"]
    rows = []
    for name, recipe in candidates():
        center, shares = fit_shares(shared, recipe)
        for seed, share in zip(SEEDS, shares, strict=True):
            outputs, banks, calibration, train = shared[seed]
            lesion = truth[seed] < 2
            predicted, evidence, calls = {}, {}, {}
            for s,v in outputs.items():
                selector = v["p"].max(1) < recipe.confidence
                prob = (v["p"] if recipe.evidence == "feature"
                        else mix(v["p"], v["turn_probability"], selector, share))
                predicted[s] = apply_subtype(prob, calibration)
                query = mix(v["descriptor"], v["turn_descriptor"], selector, share)
                a,b = standardized(train, query)
                evidence[s] = votes_from_similarity(b @ a[lesion].T, truth[seed][lesion], Neighbors())
                calls[s] = 1 + (v["rotation_calls"] + 2 * selector.sum() * bool(share)) / len(prob)
            gate = Gate("overall", 0.995, "fixed")
            alpha = fit(predicted["val"], evidence["val"], banks["val"]["labels"], gate)
            for s, bank in banks.items():
                p = apply(predicted[s], evidence[s], alpha, gate)[0]
                meta = dict(common=float(center), shares=shares.tolist(), applied_share=float(share),
                            gallery_trust=alpha.tolist(), train_sha256=ref[seed])
                metrics = save_case(args.output / name / f"seed{seed}" / s, bank, p, recipe, meta, calls[s])
                rows.append(dict(recipe=name, seed=seed, split=s, **metrics))
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

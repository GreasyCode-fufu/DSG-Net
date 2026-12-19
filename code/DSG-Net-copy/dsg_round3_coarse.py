"""Calibrate separate OCA evidence for the normal-versus-lesion decision."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_layers import scores
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities, standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import gallery, query, tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Coarse:
    evidence: str
    method: str
    neighbors: int
    margin: float
    bandwidth: str = "adaptive"


def protected_logit(p):
    return logit(np.clip(p, 1e-10, 1 - 1e-10))


def evidence(similarity, labels, recipe):
    if recipe.method == "vote":
        return protected_logit(votes_from_similarity(similarity, labels, recipe)[:, 2])
    pooled = []
    for group in (labels < 2, labels == 2):
        similarity_group = similarity[:, group]
        closest = np.partition(similarity_group, -recipe.neighbors, axis=1)[:, -recipe.neighbors:]
        pooled.append(logsumexp(closest / 0.045, axis=1))
    return pooled[1] - pooled[0]


def correct(base, local, alpha, margin):
    normal = base[:, 2]
    score = protected_logit(normal)
    conditional = base[:, :2] / base[:, :2].sum(1, keepdims=True)
    # The three-way normal decision compares against the stronger lesion subtype.
    distance = score - np.log(conditional.max(1))
    support = np.clip(1 - np.abs(distance) / margin, 0., 1.)
    result = expit(score + support * alpha * np.clip(local - score, -5., 5.))
    changed = support > 0
    combined = base.copy()
    combined[changed] = np.column_stack(((1 - result[changed, None]) * conditional[changed],
                                         result[changed]))
    return combined, changed


def fit_coarse(base, local, targets, margin):
    position = np.arange(len(targets)), targets

    def loss(weight):
        result, _ = correct(base, local, weight[0], margin)
        return -np.log(result[position].clip(1e-12)).mean() + 0.012 * weight[0] ** 2

    out = minimize(loss, [0.1], method="L-BFGS-B", bounds=[(0., 0.7)])
    if not out.success:
        raise ValueError(out.message)
    return float(out.x[0])


def recipes():
    for channel in ("multiview", "early", "deep", "middle_deep"):
        for method in ("vote", "density"):
            for neighbors in (12, 36):
                for margin in (1.25, 3.0):
                    recipe = Coarse(channel, method, neighbors, margin)
                    yield f"{channel}_{method}_{neighbors}_{margin:g}", recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {item["seed"]: item for item in json.loads(
        Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        anchor = history[seed]
        root = args.bank_root
        train = read_bank(root / "multiview_embeddings", seed, "train")
        layers = read_bank(root / "layer_embeddings", seed, "train")
        if not (np.array_equal(train["paths"], layers["paths"])
                and np.array_equal(train["labels"], layers["labels"])):
            raise ValueError("Layer and multiview gallery rows are different")
        weights = np.array(anchor["view_weights"])
        train_labels = train["labels"]
        lesion = train_labels < 2
        reference = gallery(tensors(train), "weighted", weights)
        bundle = (train, layers)
        old, similarities, votes, base = {}, {}, {}, {}
        for split in ("val", "test"):
            old[split] = read_bank(root / "original", seed, split)
            multi = read_bank(root / "multiview_embeddings", seed, split)
            layer = read_bank(root / "layer_embeddings", seed, split)
            bank = old[split]
            bundle += (bank, multi, layer)
            for other in (multi, layer):
                if not (np.array_equal(bank["paths"], other["paths"])
                        and np.array_equal(bank["labels"], other["labels"])
                        and not set(bank["paths"]) & set(train["paths"])):
                    raise ValueError("Layer, query and gallery rows do not align")
            encoded = query(tensors(multi), "views", weights, bank)
            library, probe = standardized(reference, encoded)
            multi_sim = probe @ library.T
            shallow, _, deep = scores(layers, layer, np.ones(len(train_labels), dtype=bool))
            similarities[split] = dict(multiview=multi_sim, early=shallow, deep=deep,
                                       middle_deep=0.65 * multi_sim + 0.35 * deep)
            votes[split] = votes_from_similarity(multi_sim[:, lesion], train_labels[lesion],
                                                 Coarse("multiview", "vote", 36, 0.))
            base[split] = source_probabilities(bank, anchor)["round1"]
        if {b["metadata"]["checkpoint_sha256"] for b in bundle} != {anchor["checkpoint_sha256"]}:
            raise ValueError("Checkpoint hashes are different")
        gate = Gate("overall", 0.995, "fixed")
        subtype = fit(base["val"][0], votes["val"], old["val"]["labels"], gate)
        incumbent = {s: apply(p, votes[s], subtype, gate)[0] for s, (p, _) in base.items()}
        cache = {}
        for name, recipe in recipes():
            key = (recipe.evidence, recipe.method, recipe.neighbors)
            if key not in cache:
                cache[key] = {s: evidence(a[recipe.evidence], train_labels, recipe)
                              for s, a in similarities.items()}
            local = cache[key]
            weight = fit_coarse(incumbent["val"], local["val"], old["val"]["labels"], recipe.margin)
            for s, bank in old.items():
                p, chosen = correct(incumbent[s], local[s], weight, recipe.margin)
                meta = dict(coarse_trust=weight, subtype_trust=subtype.tolist(),
                            adjusted_fraction=float(chosen.mean()), train_sha256=train["sha256"],
                            layer_train_sha256=layers["sha256"])
                metrics = save_case(args.output / name / f"seed{seed}" / s, bank, p, recipe, meta, base[s][1])
                rows.append(dict(recipe=name, seed=seed, split=s, **metrics))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

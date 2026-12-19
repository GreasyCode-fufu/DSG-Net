"""Test spatially exact right-angle and diagonal views for DSG-Net."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from dsg_round2_fusion import (ROTATION, apply_subtype, read_bank, ordered,
                               save_case, write_ranking)
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import gallery, tensors
from dsg_round2_views import ORTHOGONAL_VIEWS, SEEDS
from dsg_round3_graph import Graph, rerank, train_graph


@dataclass(frozen=True)
class Orientation:
    views: tuple
    pooling: str
    target: str
    graph: str
    threshold: float
    neighbors: int = 36
    bandwidth: str = "adaptive"


def mix(old, other, selected, anchor_share):
    result = old.copy()
    result[selected] = (1 - anchor_share) * old[selected] + anchor_share * other[selected]
    return result


def fit_share(p, q, selected, targets, calibration, limit):
    rows = np.flatnonzero(selected)
    indices = rows, targets[rows]

    def objective(w):
        candidate = apply_subtype(mix(p, q, selected, w), calibration)
        loss = -np.log(candidate[indices].clip(1e-12))
        return loss.mean() + 0.12 * w * w

    result = minimize_scalar(objective, bounds=(0, limit), method="bounded")
    if not result.success:
        raise ValueError(result.message)
    return float(result.x) if result.x > 1e-4 else 0.0


def choices():
    q, t, main, anti = ORTHOGONAL_VIEWS
    for name, views in (("quarter", (q,)), ("turns", (q, t)), ("diagonals", (main, anti)),
                        ("dihedral", (q, t, main, anti))):
        for pooling, limits in (("supplement", (0.85, 0.97)), ("replace", (0.995,))):
            for threshold in limits:
                for mode in ("prob", "both"):
                    for family in ("cosine", "reciprocal"):
                        alias = f"{name}_{pooling}_{mode}_{family}_{threshold:g}"
                        yield alias, Orientation(views, pooling, mode, family, threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orthogonal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        root = args.bank_root
        anchor = history[seed]
        weights = np.array(anchor["view_weights"])
        calibration = anchor["subtype_parameters"]
        train = read_bank(root / "multiview_embeddings", seed, "train")
        desc = gallery(tensors(train), "weighted", weights)
        lesion = train["labels"] < 2
        labels = train["labels"][lesion]
        banks = {s:read_bank(root / "original", seed, s) for s in ("val", "test")}
        all_banks = {s:(read_bank(root / "multiview_embeddings", seed, s),
                        read_bank(args.orthogonal, seed, s)) for s in banks}
        bundle = (train, *banks.values(), *(b for items in all_banks.values() for b in items))
        if {b["metadata"]["checkpoint_sha256"] for b in bundle} != {anchor["checkpoint_sha256"]}:
            raise ValueError("OCA or view caches use different DSG parameters")
        values = {}
        for split, (multi, orth) in all_banks.items():
            bank = banks[split]
            if not all(np.array_equal(bank["paths"], data["paths"])
                       and np.array_equal(bank["labels"], data["labels"]) for data in (multi, orth)):
                raise ValueError("Orthogonal view cache must follow original order")
            if set(bank["paths"]) & set(train["paths"]):
                raise ValueError("Query/gallery split overlap")
            p = softmax(ordered(bank, ROTATION), axis=2)
            scheduled = p[:, 0].max(1) < 0.995
            raw = p[:, 0]
            blended = np.einsum("nvc,v->nc", p, weights)
            usual = np.where(scheduled[:, None], blended, raw)
            features = tensors(multi)
            feature = np.where(scheduled[:, None], np.einsum("nvc,v->nc", features, weights), features[:, 0])
            values[split] = dict(p=usual, feature=feature, raw=p[:, 0], raw_feature=features[:, 0],
                                 scheduled=scheduled, orth=orth)
        for name, recipe in choices():
            src, alternate = {}, {}
            for split, v in values.items():
                orth = v["orth"]
                positions = [orth["views"].tolist().index(key) for key in recipe.views]
                x = orth["middle"][:, positions]
                z_alt = x[..., :x.shape[-1] // 2].mean(1)
                p_alt = softmax(ordered(orth, recipe.views), axis=2).mean(1)
                if recipe.pooling == "replace":
                    select = v["scheduled"]
                    p = v["raw"]
                    z = v["raw_feature"]
                else:
                    p = v["p"]
                    z = v["feature"]
                    select = p.max(1) < recipe.threshold
                src[split] = p, z, select
                alternate[split] = p_alt, z_alt
            p, _, select = src["val"]
            weight = fit_share(p, alternate["val"][0], select, banks["val"]["labels"],
                               calibration, 0.7 if recipe.pooling == "replace" else 0.5)
            estimate, votes, count = {}, {}, {}
            graph_spec = Graph(recipe.graph, 48, 0.035, "fixed")
            ctx = None
            for split, (p, z, select) in src.items():
                p_alt, z_alt = alternate[split]
                estimate[split] = apply_subtype(mix(p, p_alt, select, weight), calibration)
                vectors = mix(z, z_alt, select, weight) if recipe.target == "both" else z
                a, b = standardized(desc, vectors)
                if ctx is None:
                    ctx = train_graph(a[lesion], graph_spec.graph_k)
                scores = rerank(b @ a[lesion].T, ctx, graph_spec)
                votes[split] = votes_from_similarity(scores, labels, recipe)
                new = len(recipe.views) * select.mean() if weight else 0.
                old = 3 * values[split]["scheduled"].mean() if recipe.pooling == "supplement" else 0.
                count[split] = float(1 + new + old)
            gate = Gate("overall", 0.995, "fixed")
            alpha = fit(estimate["val"], votes["val"], banks["val"]["labels"], gate)
            for s, bank in banks.items():
                result, _ = apply(estimate[s], votes[s], alpha, gate)
                meta = dict(view_share=weight, trust=alpha.tolist(), train_sha256=train["sha256"],
                            orthogonal_view_sha256=values[s]["orth"]["sha256"])
                metric = save_case(args.output / name / f"seed{seed}" / s, bank, result, recipe,
                                   meta, count[s])
                rows.append(dict(recipe=name, seed=seed, split=s, **metric))
        print("PASS", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

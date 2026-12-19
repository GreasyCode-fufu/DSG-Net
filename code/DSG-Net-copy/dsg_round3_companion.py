"""Measure whether a second DSG checkpoint supplies complementary decision evidence."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import ROTATION, ordered, read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS
from dsg_round3_graph import Graph, inputs, rerank, train_graph
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory_gate import Gate, apply, fit, odds

SPLITS = ("val", "test")
ROUND3 = Path("runs/round3")


@dataclass(frozen=True)
class Companion:
    baseline: str
    candidate: str
    route: str
    channel: str


def available_variants():
    controls = {
        name: {42: Path("runs") / folder / name, 43: Path("runs") / folder / name,
               44: ROUND3 / "train_controls" / name}
        for name, folder in (("r2_rel_joint", "r2_relations"), ("r2_full_decay", "r2_full"))
    }
    for name in ("orientation", "orientation_augmented", "hierarchy", "orientation_restart",
                 "spectral", "scaling", "mil", "style", "ema", "resolution_training"):
        location = ROUND3 / name
        for result in sorted(location.glob("r3_*")):
            if result.is_dir():
                controls[result.name] = {seed:result for seed in SEEDS}
    return {
        name: paths for name, paths in controls.items()
        if all((paths[seed] / f"seed{seed}" / split / "predictions.csv").is_file()
               for seed in SEEDS for split in SPLITS)
    }


def features(anchor, b):
    probabilities = softmax(ordered(b, ROTATION), axis=2)
    maximum = anchor.max(1)
    mask = probabilities[:, 0].max(1) < 0.995
    plurality = probabilities.argmax(2)
    conflict = mask & (plurality.min(1) != plurality.max(1))
    return {"majority": (maximum < 0.96) | conflict, "broad": (maximum < 0.995) | conflict,
            "always": np.ones(len(anchor), dtype=bool)}


def normal_score(p):
    return np.log(p[:, 2].clip(1e-12) / p[:, :2].sum(1).clip(1e-12))


def fuse(p, side, mask, alpha):
    q = expit((1 - alpha[0]) * odds(p[mask]) + alpha[0] * odds(side[mask]))
    normal = expit((1 - alpha[1]) * normal_score(p[mask]) + alpha[1] * normal_score(side[mask]))
    new = p.copy()
    new[mask] = np.column_stack(((1 - normal) * (1 - q), (1 - normal) * q, normal))
    return new


def fit_companion(p, q, mask, labels, channel):
    # Robust fitting emphasizes the uncertain minority and shrinks each alternate channel.
    selected = np.flatnonzero(mask)
    idx = selected, labels[selected]
    weights = (1.0 / np.sqrt(np.bincount(labels)[idx[1]]))

    def objective(alpha):
        estimates = fuse(p, q, mask, alpha)[idx]
        return -np.average(np.log(estimates.clip(1e-12)), weights=weights) + 0.045 * np.square(alpha).sum()

    bounds = [(0., 0.65) if channel in ("both", alternative) else (0., 0.)
              for alternative in ("subtype", "normal")]
    result = minimize(objective, [0., 0.], method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def companion_bank(root, seed, banks):
    probabilities = {}
    checksums = {}
    for split, original in banks.items():
        p = read_probabilities(root, seed, split, original)
        meta = json.loads((root / f"seed{seed}" / split / "provenance.json").read_text())
        if meta["seed"] != seed or meta["split"] != split:
            raise ValueError("Companion architecture results had incorrect provenance")
        checksums[split] = meta["checkpoint_sha256"]
        probabilities[split] = p
    if checksums["val"] != checksums["test"]:
        raise ValueError("Companion parameter snapshots differ")
    return probabilities, checksums["val"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    parser.add_argument("--only", nargs="+", metavar="BACKBONE")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {item["seed"]: item for item in json.loads(
        Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    names = available_variants()
    if args.only:
        names = {key:names[key] for key in args.only}
    rows = []
    for seed in SEEDS:
        ref, banks, reference, labels, similarity, raw = inputs(args.bank_root, seed, history[seed])
        context = train_graph(reference, 48)
        variants = {}
        for name, family, strength in (("cosine", "cosine", 0.0), ("reciprocal", "reciprocal", 0.035)):
            recipe = Graph(family, 48, strength, "fixed")
            p = {s: votes_from_similarity(rerank(a, context, recipe), labels, recipe)
                 for s, a in similarity.items()}
            gate = Gate("overall", 0.995, "fixed")
            alpha = fit(raw["val"][0], p["val"], banks["val"]["labels"], gate)
            variants[name] = {s:apply(v[0], p[s], alpha, gate)[0] for s, v in raw.items()}
        extra = {name:companion_bank(roots[seed], seed, banks) for name, roots in names.items()}
        if not args.only:
            for name, folder in (("full_joint_views", "full_joint"), ("distill_views", "distill_blend")):
                donor = {s:read_bank(args.bank_root / folder, seed, s) for s in banks}
                if len({d["metadata"]["checkpoint_sha256"] for d in donor.values()}) != 1:
                    raise ValueError("Unmatched companion bank")
                for s, d in donor.items():
                    if not (np.array_equal(d["paths"], banks[s]["paths"])
                            and np.array_equal(d["labels"], banks[s]["labels"])):
                        raise ValueError("Companion bank paths or labels mismatch")
                extra[name] = ({s:softmax(ordered(d, ("raw",))[:, 0], axis=1)
                                for s, d in donor.items()}, donor["val"]["metadata"]["checkpoint_sha256"])
        for variant, probabilities in variants.items():
            routes = {s:features(probabilities[s], b) for s, b in banks.items()}
            for name, (side, checksum) in extra.items():
                for route in ("majority", "broad", "always"):
                    mask = {s:x[route] for s, x in routes.items()}
                    for channel in ("subtype", "normal", "both"):
                        recipe = Companion(variant, name, route, channel)
                        alias = f"{variant}_{name}_{route}_{channel}"
                        alpha = fit_companion(probabilities["val"], side["val"], mask["val"],
                                              banks["val"]["labels"], channel)
                        for s, bank in banks.items():
                            prediction = fuse(probabilities[s], side[s], mask[s], alpha)
                            views = raw[s][1] + float(mask[s].mean()) if alpha.any() else raw[s][1]
                            meta = dict(trust=alpha.tolist(), companion_checkpoint_sha256=checksum,
                                        train_sha256=ref["sha256"])
                            metrics = save_case(args.output / alias / f"seed{seed}" / s, bank,
                                                prediction, recipe, meta, views)
                            rows.append(dict(recipe=alias, seed=seed, split=s, **metrics))
        print("PASS", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

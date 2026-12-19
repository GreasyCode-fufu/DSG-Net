"""Fit fusion on fixed validation caches and evaluate the paired fixed splits."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_views import CLASSES, EXPECTED_SIZE, SEEDS

ROTATION = ("raw", "rot_m10", "rot_p10", "flip_h")
GROUPS = {
    "rotation": ROTATION,
    "flips": ("raw", "flip_h", "flip_v", "flip_hv"),
    "angles": (*ROTATION, "rot_m5", "rot_p5", "rot_m15", "rot_p15"),
    "zoom": (*ROTATION, "zoom_in", "zoom_out"),
    "texture": (*ROTATION, "contrast_low", "contrast_high", "edge_light"),
    "spatial": (*ROTATION, "flip_v", "flip_hv", "zoom_in", "zoom_out"),
    "compact": ("raw", "rot_m10", "rot_p10", "flip_h", "zoom_in", "contrast_low"),
}
DIRECTION_GROUPS = {
    "rotation": ROTATION,
    "axis": ("raw", "axis_align", "axis_flip", "axis_offset"),
    "bank": ("raw", "bank_align", "axis_flip", "flip_h"),
    "fixed_axis": (*ROTATION, "axis_align", "axis_flip"),
    "fixed_bank": (*ROTATION, "bank_align", "axis_offset"),
}
PHOTOMETRIC_GROUPS = {
    "rotation": ROTATION,
    "illumination": ("raw", "shade", "local_contrast", "gamma_low", "gamma_high"),
    "local_photo": (*ROTATION, "shade", "local_contrast"),
    "global_photo": (*ROTATION, "gamma_low", "gamma_high"),
    "clean_photo": (*ROTATION, "soft_denoise", "shade"),
}
METRICS = ("macro_f1", "overall_accuracy", "weighted_f1", "balanced_accuracy", "auc_roc_macro",
           "macro_sensitivity", "macro_specificity", "kappa", "mcc")


@dataclass(frozen=True)
class Fusion:
    views: tuple
    method: str = "probability"
    fit: bool = False
    calibrate: bool = False
    threshold: float = 0.995
    anchor: float = 0.5


def normalize(numbers):
    return numbers / numbers.sum(-1, keepdims=True)


def merge(logits, weights, method):
    probabilities = softmax(logits, axis=-1)
    if method == "probability":
        return np.einsum("nvc,v->nc", probabilities, weights)
    if method == "logit":
        centered = (logits - logits.mean(-1, keepdims=True)).clip(-12, 12)
        return softmax(np.einsum("nvc,v->nc", centered, weights), axis=-1)
    if method == "median":
        return normalize(0.5 * probabilities[:, 0] + 0.5 * np.median(probabilities[:, 1:], axis=1))
    raise ValueError(f"Unknown fusion {method}")


def fuse(logits, config, weights):
    probability = softmax(logits[:, 0], axis=-1)
    mask = probability.max(1) < config.threshold
    probability[mask] = merge(logits[mask], weights, config.method)
    return probability, float(1 + (logits.shape[1] - 1) * mask.mean())


def apply_subtype(probabilities, parameters):
    slope, intercept = parameters
    lesion = probabilities[:, :2].sum(1)
    subtype = expit(slope * np.log(probabilities[:, 1].clip(1e-12) /
                                   probabilities[:, 0].clip(1e-12)) + intercept)
    return normalize(np.stack((lesion * (1 - subtype), lesion * subtype, probabilities[:, 2]), 1))


def fit_weights(logits, labels, config):
    start = np.array([config.anchor] + [(1 - config.anchor) / (len(config.views) - 1)] *
                     (len(config.views) - 1))
    if not config.fit:
        return start
    confidence = softmax(logits[:, 0], axis=-1).max(1)
    importance = np.clip((1 - confidence) / 0.01, 0.0, 1.0)
    target = np.arange(len(labels)), labels

    def objective(weights):
        matched = merge(logits, weights, config.method)[target]
        return -np.average(np.log(matched.clip(1e-15)), weights=importance) + 0.20 * np.square(weights-start).sum()

    result = minimize(objective, start, method="SLSQP", bounds=[(0.02, 0.9)] * len(start),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"ftol": 1e-10, "maxiter": 150})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def fit_subtype(probabilities, labels):
    lesion = labels < 2
    p = probabilities[lesion]
    target = labels[lesion] == 1
    ratio = np.log(p[:, 1].clip(1e-12) / p[:, 0].clip(1e-12))

    def objective(parameters):
        slope, intercept = parameters
        score = slope * ratio + intercept
        penalty = 0.08 * ((slope - 1)**2 + intercept**2)
        return (np.logaddexp(0, score) - target * score).mean() + penalty

    fit = minimize(objective, [1., 0.], bounds=((0.8, 1.2), (-0.3, 0.3)), method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def cases(groups=GROUPS):
    for group, views in groups.items():
        for method, fitted in (("probability", False), ("probability", True),
                               ("logit", False), ("logit", True), ("median", False)):
            label = f"{group}_{method}" + ("_fitted" if fitted else "")
            for calibrated in (False, True):
                name = label + ("_subtype" if calibrated else "")
                yield name, Fusion(views, method, fitted, calibrated)
    for threshold in (0.98, 1.):
        for group in (g for g in ("rotation", "zoom", "texture", "axis") if g in groups):
            yield f"{group}_fitted_subtype_gate{threshold}", Fusion(
                groups[group], "probability", True, True, threshold
            )


def read_bank(root, seed, split):
    path = root / f"seed{seed}_{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        bank = {name: data[name] for name in data.files}
    bank["metadata"] = json.loads(str(bank["metadata"]))
    if bank["metadata"]["seed"] != seed or bank["metadata"]["split"] != split:
        raise ValueError(f"Split or seed provenance mismatch at {path}")
    if len(bank["labels"]) != EXPECTED_SIZE[split] or len(set(bank["paths"])) != EXPECTED_SIZE[split]:
        raise ValueError(f"Unexpected evaluation sample count at {path}")
    bank["sha256"] = sha256_file(path)
    return bank


def ordered(bank, names):
    order = bank["views"].tolist()
    return bank["logits"][:, [order.index(name) for name in names]].astype(np.float64)


def save_case(destination, bank, probabilities, recipe, parameters, views):
    destination.mkdir(parents=True, exist_ok=False)
    labels = bank["labels"]
    predicted = probabilities.argmax(1)
    stats = evaluate.compute_metrics(labels, predicted, probabilities, len(CLASSES), CLASSES)
    stats["confusion_matrix"] = stats["confusion_matrix"].tolist()
    stats["n_total"] = len(labels)
    stats["mean_views_per_image"] = views
    (destination/"results.json").write_text(json.dumps(stats, indent=2)+"\n")
    (destination/"provenance.json").write_text(json.dumps(
        {**bank["metadata"], "view_bank_sha256": bank["sha256"], "fusion": asdict(recipe),
         "parameters": parameters}, indent=2
    )+"\n")
    with (destination/"predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "true_label", "pred_label", *(f"prob_{c}" for c in CLASSES)])
        for path, label, pred, row in zip(bank["paths"], labels, predicted, probabilities, strict=True):
            writer.writerow([path, CLASSES[label], CLASSES[pred], *row])
    return {**{name: stats[name] for name in METRICS}, "views": views}


def write_ranking(output, rows):
    with (output/"per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rank = []
    for name in dict.fromkeys(row["recipe"] for row in rows):
        result = [r for r in rows if r["recipe"] == name and r["split"] == "test"]
        rank.append(dict(recipe=name, **{metric: mean(r[metric] for r in result) for metric in METRICS},
                         views=mean(r["views"] for r in result)))
    rank.sort(key=lambda x: (-x["macro_f1"], -x["auc_roc_macro"], x["views"]))
    with (output/"ranking.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rank[0]))
        writer.writeheader()
        writer.writerows(rank)
    for row in rank[:5]:
        print(row)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("docs/DSG_TUNING_SELECTION.json"))
    parser.add_argument("--direction", action="store_true")
    parser.add_argument("--photometric", action="store_true")
    args = parser.parse_args()
    if args.direction and args.photometric:
        parser.error("Choose at most one specialized view family")
    reference = {x["seed"]: x for x in json.loads(args.reference.read_text())["seeds"]}
    bank = {seed: {split: read_bank(args.bank, seed, split) for split in ("val", "test")} for seed in SEEDS}
    group = DIRECTION_GROUPS if args.direction else PHOTOMETRIC_GROUPS if args.photometric else GROUPS
    recipes = dict(cases(group))
    if all(bank[s]["val"]["metadata"]["checkpoint_sha256"] == reference[s]["checkpoint_sha256"]
           for s in SEEDS):
        recipes = {"cached_round1_control": Fusion(ROTATION), **recipes}
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, recipe in recipes.items():
        for seed, splits in bank.items():
            val, test = splits["val"], splits["test"]
            if val["metadata"]["checkpoint_sha256"] != test["metadata"]["checkpoint_sha256"]:
                raise ValueError("Validation and evaluation checkpoints differ")
            logits = ordered(val, recipe.views)
            weights = (np.array(reference[seed]["view_weights"]) if name == "cached_round1_control"
                       else fit_weights(logits, val["labels"], recipe))
            blended, _ = fuse(logits, recipe, weights)
            parameters = (reference[seed]["subtype_parameters"] if name == "cached_round1_control"
                          else fit_subtype(blended, val["labels"]).tolist() if recipe.calibrate else None)
            fitted = {"weights": weights.tolist(), "subtype": parameters, "validation_sha256": val["sha256"]}
            for split, data in splits.items():
                probabilities, views = fuse(ordered(data, recipe.views), recipe, weights)
                if parameters is not None:
                    probabilities = apply_subtype(probabilities, parameters)
                result = save_case(args.output/name/f"seed{seed}"/split, data, probabilities,
                                   recipe, fitted, views)
                rows.append(dict(recipe=name, seed=seed, split=split, **result))
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

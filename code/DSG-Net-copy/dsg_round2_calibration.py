"""Calibrate the lesion hierarchy against validation likelihood and soft Macro-F1."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_views import CLASSES, SEEDS

SOURCES = {
    "previous": "original_grid/cached_round1_control",
    "local": "local_memory_grid/mean_lesion_adaptive_36",
}


@dataclass(frozen=True)
class Calibration:
    base: str
    shape: str
    objective: str
    threshold: float
    regularization: float = 0.12


def read_probabilities(folder, seed, split, bank):
    file = folder/f"seed{seed}"/split/"predictions.csv"
    with file.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["image_path"] for r in rows] != bank["paths"].tolist():
        raise ValueError(f"Unexpected sample order in {file}")
    if [CLASSES.index(r["true_label"]) for r in rows] != bank["labels"].tolist():
        raise ValueError(f"Unexpected class labels in {file}")
    p = np.array([[float(r[f"prob_{c}"]) for c in CLASSES] for r in rows])
    return p/p.sum(1, keepdims=True)


def transform(p, parameters, recipe):
    selected = p.max(1) < recipe.threshold
    x = p[selected].clip(1e-12)
    lesion = np.log(x[:, :2].sum(1)/x[:, 2])
    malignant = np.log(x[:, 1]/x[:, 0])
    b0,b1,s0,s1 = parameters
    l = expit(lesion * (1+s0) + b0)
    q = expit(malignant * (1+s1) + b1)
    result = p.copy()
    result[selected] = np.column_stack((l*(1-q),l*q,1-l))
    return result


def select_parameters(p, labels, recipe):
    labels_one_hot = np.eye(3)[labels]
    priors = labels_one_hot.mean(0)
    validation_weights = 0.5 + 0.5 / (3*priors[labels])
    bounds = [(-0.32,0.32),(-0.32,0.32),(-0.16,0.16),(-0.16,0.16)]
    if recipe.shape == "bias":
        bounds[2:] = [(0.,0.), (0.,0.)]

    def loss(params):
        score = transform(p, params, recipe)
        index = np.arange(len(labels)),labels
        nll = -np.log(score[index].clip(1e-12))
        regularization = recipe.regularization * np.dot(params,params)
        if recipe.objective == "natural":
            return nll.mean() + regularization
        balanced = np.average(nll, weights=validation_weights)
        if recipe.objective == "balanced":
            return balanced + regularization
        soft = labels_one_hot.T @ score
        f1 = np.mean(2*soft.diagonal()/(soft.sum(0)+soft.sum(1)))
        return 0.5*balanced + (1-f1) + regularization

    fitted = minimize(loss, np.zeros(4), method="L-BFGS-B", bounds=bounds)
    if not fitted.success:
        raise ValueError(fitted.message)
    return fitted.x


def cases():
    for source in SOURCES:
        for shape in ("bias","affine"):
            for objective in ("natural","balanced","softf1"):
                for threshold in (0.985, 1.01):
                    yield f"{source}_{shape}_{objective}_{threshold}", Calibration(
                        source,shape,objective,threshold
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        original = {s:read_bank(args.bank_root/"original", seed, s) for s in ("val","test")}
        for name, recipe in cases():
            source = args.bank_root/SOURCES[recipe.base]
            prob = {s:read_probabilities(source, seed, s, bank) for s, bank in original.items()}
            parameters = select_parameters(prob["val"], original["val"]["labels"], recipe)
            for s, bank in original.items():
                before = source/f"seed{seed}"/s/"results.json"
                count = json.loads(before.read_text())["mean_views_per_image"]
                outputs = transform(prob[s], parameters, recipe)
                result = save_case(args.output/name/f"seed{seed}"/s, bank, outputs, recipe,
                                   dict(fitted=parameters.tolist(),input=str(source)),count)
                rows.append(dict(recipe=name,seed=seed,split=s,**result))
    write_ranking(args.output,rows)


if __name__ == "__main__":
    main()

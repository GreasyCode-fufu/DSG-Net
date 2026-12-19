"""Estimate four-view DSG weights using same-seed validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

import evaluate
from models.dsg_tuning import Recipe, build, image_views
from run_dsg_trial import CLASSES, DATA, ROOT
from consensus_manifest import sha256_file

def fit_gated_rotation(probabilities, labels):
    uncertain = probabilities[:, 0].max(1) < 0.99
    x = probabilities[uncertain].astype(np.float64)
    targets = labels[uncertain]
    if not len(x):
        raise ValueError("No validation images with original confidence below 0.99")
    anchor = np.array([0.5, 1/6, 1/6, 1/6])
    result = {"n_fitting_images": int(uncertain.sum())}
    for classes, name in ((1, "rotate_shared"), (3, "rotate_class")):
        start = np.broadcast_to(anchor[:, None], (4, classes)).copy()

        def objective(weights):
            matrix = weights.reshape(start.shape)
            mixed = (x * matrix).sum(axis=1)
            probability = mixed[np.arange(len(targets)), targets] / mixed.sum(1)
            return -np.log(probability.clip(1e-30)).mean() + 0.16 * np.square(matrix - start).sum()

        fit = minimize(objective, start.ravel(), bounds=[(0.04, 0.82)] * start.size,
                       constraints={"type": "eq", "fun": lambda w: w.reshape(start.shape).sum(0) - 1},
                       method="SLSQP", options={"ftol": 1e-11})
        weights = fit.x.reshape(start.shape)
        if not fit.success or not np.allclose(weights.sum(0), 1):
            raise ValueError(fit.message)
        result[name] = weights.squeeze().tolist()
    return result


def fit_stable_rotation(probabilities, labels):
    """Fit symmetric or softly gated weights with the same original-view prior."""
    anchor = np.array([0.5, 1/6, 1/6, 1/6])
    confidence = probabilities[:, 0].max(1)
    sample_weight = np.clip((1 - confidence) / 0.01, 0, 1)
    x = probabilities.astype(np.float64)
    fits = {}
    for symmetric in (False, True):
        start = np.array([0.5, 1/3, 1/6]) if symmetric else anchor

        def expand(w):
            return np.array([w[0], w[1] / 2, w[1] / 2, w[2]]) if symmetric else w

        def objective(w):
            weights = expand(w)
            mixed = np.einsum("nvc,v->nc", x, weights)
            nll = -np.log(mixed[np.arange(len(labels)), labels].clip(1e-30))
            return np.average(nll, weights=sample_weight) + 0.16 * np.square(weights - anchor).sum()

        fit = minimize(objective, start, method="SLSQP", bounds=[(0.08, 0.82)] * len(start),
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                       options={"ftol": 1e-11})
        if not fit.success or not np.isclose(fit.x.sum(), 1):
            raise ValueError(fit.message)
        fits["stable_symmetric" if symmetric else "stable_soft"] = expand(fit.x).tolist()
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation", action="store_true")
    parser.add_argument("--stable-rotation", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stable_rotation and not args.rotation:
        parser.error("--stable-rotation requires --rotation")
    output = args.output or ROOT / ("runs/rotation_view_fit" if args.rotation else "runs/view_fit_inputs")
    output.mkdir(exist_ok=False)
    records = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())["trials"]
    paths, labels = evaluate.load_test_data(DATA / "val", CLASSES)
    if len(paths) != 427:
        raise ValueError("Unexpected validation split")
    device = torch.device("cuda:0")
    transform = evaluate.build_transform(224, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    for record in records:
        weights = Path(record["weights"])
        if sha256_file(weights) != record["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        model = build(Recipe())
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.to(device).eval()
        forward = model.forward
        if args.rotation:
            predictions = []
            for index in range(4):
                def evaluate_view(x, index=index):
                    if not index:
                        return forward(x)
                    return forward(image_views(x, "rotate_flip")[index - 1])

                model.forward = evaluate_view
                probability, _ = evaluate.run_inference(model, paths, transform, 64, device)
                predictions.append(probability)
            probabilities = np.stack(predictions, axis=1)
            result = (fit_stable_rotation(probabilities, labels) if args.stable_rotation
                      else fit_gated_rotation(probabilities, labels))
        else:
            predictions = []
            for dims in ((), (-1,), (-2,), (-1, -2)):
                model.forward = lambda x, dims=dims: forward(x.flip(dims) if dims else x)
                probability, _ = evaluate.run_inference(model, paths, transform, 64, device)
                predictions.append(probability[np.arange(len(labels)), labels])
            x = np.stack(predictions, axis=1).astype(np.float64)
            anchor = np.array([0.5, 1/6, 1/6, 1/6])
            result = {}
            for name, regularization in (("weak", 0.04), ("strong", 0.20)):
                fit = minimize(lambda w: -np.log((x @ w).clip(1e-30)).mean() +
                               regularization * np.square(w - anchor).sum(),
                               x0=anchor, bounds=[(0.04, 0.82)] * 4,
                               constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                               method="SLSQP", options={"ftol": 1e-11})
                if not fit.success or not np.isclose(fit.x.sum(), 1):
                    raise ValueError(fit.message)
                result[name] = fit.x.tolist()
        seed = record["seed"]
        result["source_sha256"] = record["checkpoint_sha256"]
        result["split"] = str(DATA / "val")
        (output / f"seed{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(seed, result)


if __name__ == "__main__":
    main()

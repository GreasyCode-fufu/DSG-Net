"""Run a paired DSG-Net evaluation using the original metric implementation."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import torch
from torchvision import transforms

import evaluate
from consensus_manifest import sha256_file
from models.dsg_tuning import RECIPES, apply_gains, build, enable_dual, enable_flips, enable_soft_cam

from models.dsg_warm import WARM, build_warm

ROOT = Path(__file__).resolve().parent
DATA = Path("/home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1")
CLASSES = ["Benign_lesions", "Malignant_lesions", "body_of_stomach_normal"]



def read_validation_predictions(batch, model, seed, checkpoint_digest):
    source = ROOT / "runs" / batch / model / f"seed{seed}/val/predictions.csv"
    upstream = json.loads(source.with_name("provenance.json").read_text())
    if (upstream["split"], upstream["seed"], upstream["checkpoint_sha256"]) != (
        "val", seed, checkpoint_digest,
    ):
        raise ValueError("Calibration requires same-seed validation predictions from this checkpoint")
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    validation = (DATA / "val").resolve()
    image_paths = {Path(row["image_path"]).resolve() for row in rows}
    if len(rows) != 427 or len(image_paths) != 427 or any(validation not in p.parents for p in image_paths):
        raise ValueError("Calibration requires the original validation split")
    return rows, source


def calibrated_gate(seed, checkpoint_digest, cap):
    import numpy as np

    rows, path = read_validation_predictions("probes", "baseline", seed, checkpoint_digest)
    confidence = np.array([float(row[f"prob_{row['pred_label']}"]) for row in rows])
    classes = np.array([CLASSES.index(row["pred_label"]) for row in rows])
    target_fraction = float((confidence < cap).mean())
    thresholds = [np.quantile(confidence[classes == label], target_fraction)
                  for label in range(len(CLASSES))]
    return {"class_thresholds": np.clip(thresholds, 0.98, 0.999).tolist(),
            "validation_sha256": sha256_file(path), "target_fraction": target_fraction}


def calibrated_bias(recipe, seed, checkpoint_digest):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    rows, source = read_validation_predictions(recipe.bias_batch, recipe.bias_source, seed, checkpoint_digest)
    labels = np.array([CLASSES.index(row["true_label"]) for row in rows])
    logits = np.log(np.array([[float(row[f"prob_{name}"]) for name in CLASSES]
                             for row in rows]).clip(1e-7))
    metadata = {"validation_sha256": sha256_file(source), "validation_predictions": str(source)}
    if recipe.subtype_calibration:
        lesion = labels < 2
        log_odds = logits[lesion, 1] - logits[lesion, 0]
        malignant = labels[lesion] == 1

        def binary_loss(parameters):
            fitted = parameters[0] * log_odds + parameters[1]
            return (np.logaddexp(0, fitted) - malignant * fitted).mean() + (
                0.08 * ((parameters[0] - 1) ** 2 + parameters[1] ** 2)
            )

        fit = minimize(binary_loss, [1, 0], method="L-BFGS-B", bounds=[(0.8, 1.2), (-0.3, 0.3)])
        if not fit.success:
            raise RuntimeError(fit.message)
        return {**metadata, "subtype_parameters": fit.x.tolist()}
    if recipe.vector_calibration:
        centered = logits - logits.mean(1, keepdims=True)

        def vector_loss(parameters):
            scaled = centered * (1 + parameters[:3]) + parameters[3:]
            nll = logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]
            return nll.mean() + 0.12 * np.dot(parameters, parameters)

        bounds = [(-0.20, 0.20)] * 3 + [(-0.3, 0.3)] * 3
        fit = minimize(vector_loss, np.zeros(6), method="L-BFGS-B", bounds=bounds)
        if not fit.success:
            raise RuntimeError(fit.message)
        return {**metadata, "vector_scale": (1 + fit.x[:3]).tolist(), "offset": fit.x[3:].tolist()}
    weight = 1 / np.bincount(labels)[labels] if recipe.balanced else None

    def objective(bias):
        shifted = logits + bias
        nll = logsumexp(shifted, axis=1) - shifted[np.arange(len(labels)), labels]
        return np.average(nll, weights=weight) + 0.08 * np.dot(bias, bias)

    result = minimize(objective, np.zeros(3), bounds=[(-0.3, 0.3)] * 3, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return {**metadata, "offset": result.x.tolist()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*RECIPES, *WARM))
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("batch", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--result-name")
    parser.add_argument("--policy", choices=RECIPES)
    parser.add_argument("--calibration-source", type=Path, metavar="BATCH/MODEL",
                        help="Fit calibration to this matching val result under runs")
    args = parser.parse_args()
    recipe = RECIPES.get(args.policy or args.model, RECIPES["baseline"])
    if args.calibration_source:
        if (not recipe.bias_source or len(args.calibration_source.parts) != 2
                or args.calibration_source.is_absolute() or ".." in args.calibration_source.parts):
            parser.error("--calibration-source requires a calibration policy and a relative BATCH/MODEL")
        batch, model = args.calibration_source.parts
        recipe = replace(recipe, bias_batch=batch, bias_source=model)
    if args.policy and args.model not in WARM:
        parser.error("--policy is for warm-trained architectures")
    if args.result_name is not None and not args.result_name.isidentifier():
        parser.error("--result-name must be a valid configuration identifier")
    identifier = args.result_name or (f"{args.model}__{args.policy}" if args.policy else args.model)
    if args.model in WARM and not args.weights:
        parser.error("Warm variants require --weights")
    source = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())
    record = next(row for row in source["trials"] if row["seed"] == args.seed)
    weights = args.weights or Path(record["weights"])
    digest = sha256_file(weights)
    if not args.weights and digest != record["checkpoint_sha256"]:
        raise ValueError(f"Unexpected baseline checkpoint: {weights}")
    view_weights = None
    if recipe.view_fit:
        fit_dir = "rotation_view_fit" if recipe.view_kind.startswith("rotate") else "view_fit_inputs"
        if recipe.view_fit in ("stable_soft", "stable_symmetric"):
            fit_dir = "rotation_stable_weights"
        fit_path = ROOT / "runs" / fit_dir / f"seed{args.seed}.json"
        fit = json.loads(fit_path.read_text())
        if fit["source_sha256"] != digest:
            raise ValueError("Fitted view weights require the same checkpoint")
        view_weights = fit[recipe.view_fit]
    calibration = calibrated_bias(recipe, args.seed, digest) if recipe.bias_source else None
    gate = calibrated_gate(args.seed, digest, recipe.gate_confidence) if recipe.class_gate else None
    out = args.batch / identifier / f"seed{args.seed}" / args.split
    out.mkdir(parents=True, exist_ok=False)
    (out / "provenance.json").write_text(json.dumps({
        "seed": args.seed, "split": args.split, "weights": str(weights),
        "checkpoint_sha256": digest, "architecture": args.model, "recipe": vars(recipe), "calibration": calibration, "view_weights": view_weights, "gate": gate,
    }, indent=2) + "\n")

    def load_model(path, device, name, num_classes):
        model = (build_warm(args.model, num_classes) if args.model in WARM
                 else build(recipe, num_classes))
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if hasattr(model, "oca2") or any(hasattr(block, "dose") for block in model.stages[2]):
            apply_gains(model, recipe)
        elif (recipe.oca_gain, recipe.dose_gain) != (1., 1.):
            raise ValueError("Module gain calibration requires DSG modules")
        if recipe.cam:
            enable_soft_cam(model, recipe.cam)
        if recipe.dual:
            enable_dual(model, recipe.gated)
        if recipe.flips:
            enable_flips(model, recipe, view_weights, gate["class_thresholds"] if gate else None)
        if recipe.subtype_calibration:
            from torch.nn import functional as F
            slope, intercept = calibration["subtype_parameters"]
            forward = model.forward
            def separate(x):
                logits = forward(x).float()
                lesion = torch.logsumexp(logits[:, :2], 1) - logits[:, 2]
                subtype = (logits[:, 1] - logits[:, 0]) * slope + intercept
                mass = F.logsigmoid(lesion)
                return torch.stack((mass + F.logsigmoid(-subtype), mass + F.logsigmoid(subtype),
                                    F.logsigmoid(-lesion)), 1)
            model.forward = separate
        elif recipe.vector_calibration:
            model.register_buffer("class_scale", torch.tensor(calibration["vector_scale"]), persistent=False)
            model.register_buffer("class_bias", torch.tensor(calibration["offset"]), persistent=False)
            forward = model.forward
            def vector_corrected(x):
                logits = forward(x).float().softmax(1).clamp_min(1e-7).log()
                centered = logits - logits.mean(1, keepdim=True)
                return centered * model.class_scale + model.class_bias
            model.forward = vector_corrected
        elif calibration:
            model.register_buffer("class_bias", torch.tensor(calibration["offset"]), persistent=False)
            forward = model.forward
            def corrected(x):
                return forward(x) + model.class_bias
            model.forward = corrected
        return model.to(device).eval()

    evaluate.load_model = load_model
    if recipe.flips or recipe.cam or recipe.dual:
        run_inference = evaluate.run_inference
        def count_views(model, images, transform, batch_size, device):
            model.extra_views = 0
            result, efficiency = run_inference(model, images, transform, batch_size, device)
            efficiency["mean_views_per_image"] = 1 + model.extra_views / len(images)
            return result, efficiency
        evaluate.run_inference = count_views
    if recipe.dual:
        def pair_transform(img_size, norm_mean, norm_std):
            bilinear = transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR)
            bicubic = transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC)
            postprocess = transforms.Compose([transforms.CenterCrop(img_size), transforms.ToTensor(),
                                              transforms.Normalize(norm_mean, norm_std)])
            return lambda image: torch.cat((postprocess(bilinear(image)), postprocess(bicubic(image))))
        evaluate.build_transform = pair_transform
    elif recipe.bicubic or recipe.short_side != 256 or recipe.interpolation:
        resize_size = ((recipe.short_side, recipe.short_side)
                       if recipe.resize_square else recipe.short_side)

        def transform(img_size, norm_mean, norm_std):
            return transforms.Compose([
                transforms.Resize(resize_size, interpolation=getattr(transforms.InterpolationMode,
                                      recipe.interpolation or ("BICUBIC" if recipe.bicubic else "BILINEAR"))),
                transforms.CenterCrop(img_size), transforms.ToTensor(),
                transforms.Normalize(norm_mean, norm_std),
            ])
        evaluate.build_transform = transform
    evaluate.main(argparse.Namespace(
        model=identifier, weights=str(weights), data_path=str(DATA / args.split),
        class_names=CLASSES, img_size=args.img_size, norm_mean=None, norm_std=None,
        run_meta=None, batch_size=64, device="cuda:0", out_dir=str(out),
        bootstrap=False, n_bootstrap=1000, bootstrap_seed=42,
    ))


if __name__ == "__main__":
    main()

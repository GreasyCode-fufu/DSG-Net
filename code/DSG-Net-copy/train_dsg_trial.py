"""Train one DSG-Net seed using the reference training loop."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

import train_cle_fair as trainer
from consensus_manifest import sha256_file
from models.dsg_round2 import (ATTENTION, CONSISTENCY, CROSS, FROM_IMAGENET, HARD_SAMPLING, HIGH_RESOLUTION, RELATIONS, ROUND2,
                               is_round2_parameter)
from models.dsg_round3 import (EMA_RESTART, HIERARCHY, ORIENTATION, ORIENTATION_AUGMENTED, ORIENTATION_RESTART, RESOLVED, SMALL,
                               is_orientation_parameter)
from models.dsg_round3_style import STYLE
from models.dsg_round3_mil import MIL
from models.dsg_round3_spectral import SPECTRAL
from models.dsg_round4 import R4_ARCHIVE, R4_DIHEDRAL, R4_DISTILL, R4_EQUIV, R4_PRIOR, R4_RESTART, is_round4_parameter
from models.dsg_warm import ADAPT, FULL, LESION, LOCAL, SELECT, WARM, build_warm
from run_dsg_trial import DATA, ROOT


def is_adapter(name):
    return (is_round2_parameter(name) or is_orientation_parameter(name)
            or is_round4_parameter(name) or name.startswith("r3_mil."))


ADAPTER_TRIALS = (*ROUND2, *ORIENTATION, *HIERARCHY, *MIL, *STYLE, *R4_DISTILL, *R4_EQUIV)


def load_checkpoint(model, weights, name):
    path = Path(weights)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"subtype.weight", "subtype.bias"} if name in LESION else set()
    if name == "select_oca_pyramid":
        expected = {"oca1.pyramid_scale", "oca2.pyramid_scale"}
    if name in ADAPTER_TRIALS:
        expected = {key for key in model.state_dict() if is_adapter(key)}
    result = model.load_state_dict(state, strict=False)
    if set(result.missing_keys) != expected or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {result}")
    if name in LOCAL:
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                if key.endswith(".dose.scale"):
                    parameter.mul_(6)
    trainable = []
    for key, parameter in model.named_parameters():
        update = (key.startswith("subtype.") if name in LESION
                  else key.startswith(("oca1.", "oca2.")) or ".dose." in key)
        if name in SELECT and key.startswith(("head.", "norm.")):
            update = True
        if name in LOCAL:
            update = key.startswith(("stages.2.", "stages.3.", "head.", "norm.", "oca2."))
        if name in ADAPT:
            update = key.startswith(("stages.3.", "head.", "norm."))
        if name in ADAPTER_TRIALS:
            update = key.startswith(("stages.3.2.", "head.", "norm.")) or is_adapter(key)
        if name in (*HIERARCHY, *MIL, *STYLE, *R4_DISTILL, *R4_EQUIV) and key.startswith(("oca2.", "stages.2.8.")):
            update = True
        if name in RESOLVED and key.startswith(("oca2.", "stages.2.", "stages.3.")):
            update = True
        parameter.requires_grad_(update)
        if update:
            trainable.append(key)
    return {"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
            "trainable": trainable, "all_trainable_backbone_parameters_loaded": True,
            "missing_keys": sorted(expected), "unexpected_keys": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=WARM)
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("batch", type=Path)
    parser.add_argument("--independent-loader-rng", action="store_true")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()
    if args.model in R4_ARCHIVE:
        parser.error("Use the archived historical weights with run_dsg_trial.py")
    if (args.model in (*HIGH_RESOLUTION, *RESOLVED)) != (args.img_size > 224):
        parser.error("High-resolution arms require an image size larger than 224")
    src = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())
    record = next(row for row in src["trials"] if row["seed"] == args.seed)
    restarted = args.model in (*FROM_IMAGENET, *ORIENTATION_RESTART, *SMALL, *EMA_RESTART, *R4_RESTART)
    full = args.model in FULL or restarted
    weights = ("/home/login/data/cle/sunfuxiang/classifyML/pth/convnext_tiny_1k_224_ema.pth"
               if full else record["weights"])
    expected = ("14f3164e3ea6ac32ab3f574f528ce817696c9176fad4221e0a77a905a7360595"
                if full else record["checkpoint_sha256"])
    if args.model in SMALL:
        weights = "/home/login/data/cle/sunfuxiang/classifyML/pth/convnext_small_1k_224_ema.pth"
        expected = "fe969be0ad46c62ace0981c933ff47af59b9753365d71466efa6896571a879ad"
    if sha256_file(Path(weights)) != expected:
        raise ValueError("Baseline checkpoint checksum changed")
    folder = args.batch.resolve() / "training" / args.model / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    os.chdir(folder)
    scales = set()
    names = {}

    def make_model(name, num_classes):
        model = build_warm(args.model, num_classes)
        names.update((id(param), key) for key, param in model.named_parameters())
        scales.update(id(param) for key, param in model.named_parameters()
                      if key.endswith(".scale") or is_adapter(key))
        return model

    trainer.build_model = make_model
    if full:
        from types import SimpleNamespace
        loader = trainer.load_pretrained_weights_strict
        def load_imagenet(model, path, name):
            initializer = "convnext_tiny" if name == "r4_plain" else "convnext_tiny_cle_oca_strip"
            return loader(model, path, initializer)
        trainer.load_pretrained_weights_strict = load_imagenet
        adamw = trainer.optim.AdamW

        def optimizer(groups, **kwargs):
            enhanced = []
            regrouped = []
            for group in groups:
                regular = [p for p in group["params"] if id(p) not in scales]
                enhanced.extend(p for p in group["params"] if id(p) in scales)
                if regular:
                    regrouped.append({**group, "params": regular})
            if len(enhanced) != 5:
                raise RuntimeError("Unexpected DSG gate layout")
            regrouped.append({"params": enhanced, "lr": 1e-3, "weight_decay": 0.0})
            return adamw(regrouped, **kwargs)

        if args.model in FULL:
            trainer.optim = SimpleNamespace(AdamW=optimizer)
        elif args.model != "r2_full_reference":
            def layer_decay_optimizer(groups, **kwargs):
                base_lr = kwargs["lr"]
                by_rate = {}
                for group in groups:
                    for parameter in group["params"]:
                        name = names[id(parameter)]
                        split = name.split(".")
                        if is_orientation_parameter(name) or is_round4_parameter(name):
                            rate, wd = 10.0 * base_lr, 0.0
                        elif ".dose." in name or split[0] in ("oca1", "oca2"):
                            rate, wd = 2.5 * base_lr, 0.0
                        elif split[0] in ("stages", "downsample_layers"):
                            rate, wd = base_lr * 0.77 ** (3 - int(split[1])), 0.05
                        else:
                            rate, wd = 1.5 * base_lr, 0.05
                        by_rate.setdefault((rate, wd), []).append(parameter)
                organized = [{"params": params, "lr": rate, "weight_decay": wd}
                             for (rate, wd), params in by_rate.items()]
                return adamw(organized, **kwargs)

            trainer.optim = SimpleNamespace(AdamW=layer_decay_optimizer)
    else:
        trainer.load_pretrained_weights_strict = load_checkpoint
    if args.model in ADAPTER_TRIALS and not restarted:
        from evaluate import build_transform
        from types import SimpleNamespace

        trainer.build_val_transform = build_transform
        adamw = trainer.optim.AdamW
        residual = set()
        build_original = trainer.build_model

        def record_residuals(name, num_classes):
            model = build_original(name, num_classes)
            residual.update(id(p) for key, p in model.named_parameters() if is_adapter(key))
            return model

        def optimizer(groups, **kwargs):
            parameters = [p for group in groups for p in group["params"]]
            retained = [p for p in parameters if id(p) not in residual]
            adapters = [p for p in parameters if id(p) in residual]
            groups = [{"params": retained}]
            if adapters:
                groups.append({"params": adapters, "lr": 0.00025, "weight_decay": 0.0})
            return adamw(groups, **kwargs)

        trainer.build_model = record_residuals
        trainer.optim = SimpleNamespace(AdamW=optimizer)
    if args.model in ("adapt_consistency", "adapt_rotation_distill"):
        from dsg_distillation import make_distillation_epoch
        view_kind = "rotate_flip" if args.model == "adapt_rotation_distill" else "flip"
        trainer.train_one_epoch = make_distillation_epoch(weights, view_kind)
    if args.model in (*ORIENTATION_RESTART, *SMALL, *EMA_RESTART, *R4_RESTART):
        from evaluate import build_transform

        trainer.build_val_transform = build_transform
    epochs = 64 if args.model in R4_RESTART else 300 if args.model in FROM_IMAGENET else 120 if full else args.epochs
    early_stop = 12 if args.model in R4_RESTART else 30 if args.model in FROM_IMAGENET else 20 if full else 8
    sys.argv = [trainer.__file__, "--model", args.model, "--seed", str(args.seed),
                "--num_classes", "3", "--img_size", str(args.img_size), "--epochs", str(epochs),
                "--early-stop", str(early_stop),
                                "--num-workers", "2" if restarted else "3", "--batch-size", "32", "--lr",
                "0.0001" if full else "0.00001" if args.model in ADAPTER_TRIALS else ("0.00002" if args.model in ADAPT else "0.00003" if args.model in LOCAL else "0.00008" if args.model in SELECT else "0.0003"),
                "--label-smoothing", "0.02" if args.model in (*SELECT, *LOCAL) else "0",
                "--data-path-train", str(DATA / "train"), "--data-path-val", str(DATA / "val"),
                "--weights", weights, "--save-dir", str(folder)]
    if args.model in ADAPTER_TRIALS and not restarted:
        sys.argv.append("--retain-initial")
    if args.model in (*SMALL, *STYLE):
        sys.argv.append("--tie-break-val-loss")
    if args.model in MIL:
        sys.argv.extend(("--coarse-aux-weight", "0.25", "--tie-break-val-loss"))
    if args.model in HIERARCHY:
        sys.argv.extend(("--sub-aux-weight", "0.25", "--tie-break-val-loss"))
    if args.model in ORIENTATION:
        sys.argv.append("--tie-break-val-loss")
        if args.model not in (*ORIENTATION_AUGMENTED, *ORIENTATION_RESTART, *SPECTRAL, *EMA_RESTART, *RESOLVED):
            sys.argv.append("--aligned-train")
    if args.model in R4_EQUIV:
        from dsg_round4_equivariance import make_epoch

        trainer.train_one_epoch = make_epoch(0.0 if args.model == "r4_equiv_control" else 0.15)
        sys.argv.extend(("--tie-break-val-loss", "--validation-ema", "0.985"))
    if args.independent_loader_rng:
        sys.argv.append("--independent-loader-rng")
    if args.model in R4_DISTILL:
        from dsg_round2_consistency import make_epoch
        from dsg_round4_teacher import TEACHERS, load_teacher

        target, information = load_teacher(ROOT / TEACHERS, args.seed, expected,
                                           raw_only=args.model == "r4_distill_raw")
        trainer.train_one_epoch = make_epoch(weights, cached_targets=target)
        old_meta = trainer.build_run_meta

        def with_teacher(*args, **kwargs):
            return {**old_meta(*args, **kwargs), **information}

        trainer.build_run_meta = with_teacher
        sys.argv.extend(("--aligned-train", "--indexed-train", "--tie-break-val-loss", "--save-train-endpoints"))
    if args.model in R4_PRIOR:
        sys.argv.extend(("--train-logit-prior", "0.35"))
    if args.model in R4_DIHEDRAL:
        sys.argv.extend(("--train-quarter-turn", "0.35"))
    if args.model in R4_RESTART:
        sys.argv.extend(("--validation-ema", "0.985", "--tie-break-val-loss"))
    if args.model in RESOLVED:
        sys.argv.extend(("--validation-ema", "0.985"))
    if args.model in EMA_RESTART:
        sys.argv.extend(("--validation-ema", "0.99"))
    if args.model in (*FROM_IMAGENET, *ATTENTION, *HARD_SAMPLING, *CROSS, *HIGH_RESOLUTION):
        sys.argv.append("--save-train-endpoints")
    if args.model in (*CONSISTENCY, *HIGH_RESOLUTION, *ATTENTION, *HARD_SAMPLING):
        from dsg_round2_consistency import make_epoch

        trainer.train_one_epoch = make_epoch(weights)
        sys.argv.extend(("--aligned-train", "--tie-break-val-loss"))
    if args.model in CROSS:
        from dsg_round2_consistency import load_cached_targets, load_relations, make_epoch

        target, target_meta = load_cached_targets(ROOT/"runs/round2", args.seed, args.model, expected)
        relation = None
        if args.model in RELATIONS:
            relation, digest = load_relations(ROOT/"runs/round2", args.seed, target_meta["cle"]["checkpoint_sha256"])
            target_meta["cle"]["relation_bank_sha256"] = digest
        trainer.train_one_epoch = make_epoch(weights, target, relation)
        build_meta = trainer.build_run_meta

        def with_teacher_meta(*meta_args, **meta_kwargs):
            return {**build_meta(*meta_args, **meta_kwargs), "cached_teachers": target_meta}

        trainer.build_run_meta = with_teacher_meta
        sys.argv.extend(("--aligned-train", "--indexed-train", "--tie-break-val-loss"))
    if args.model in HARD_SAMPLING:
        sys.argv.append("--sample-with-replacement")
        if args.model != "r2_hard_uniform":
            manifest = ROOT / "runs" / "round2" / "difficulty" / f"seed{args.seed}.json"
            if json.loads(manifest.read_text())["checkpoint_sha256"] != expected:
                raise ValueError("The training difficulty manifest used a different teacher")
            sys.argv.extend(("--train-sample-weights", str(manifest)))
    if args.model == "adapt_sqrt_prior":
        sys.argv.extend(("--class-weight-mode", "sqrt_inverse"))
    if args.model == "adapt_pair":
        sys.argv.extend(("--pair-margin", "0.3", "--pair-weight", "0.20",
                         "--pair-partners", "1,0,0"))
    print(json.dumps({"command": sys.argv}), flush=True)
    source = Path(trainer.__file__).read_text()
    start = source.rindex("if __name__ ==")
    cli = "\n" * source.count("\n", 0, start) + source[start:]
    exec(compile(cli, trainer.__file__, "exec"), {**vars(trainer), "__name__": "__main__"})


if __name__ == "__main__":
    main()

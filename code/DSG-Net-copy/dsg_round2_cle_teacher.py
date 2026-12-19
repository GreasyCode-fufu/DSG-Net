"""Read the packaged CLE-Net safely as a source of training-only soft targets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

CLASSES = ("Benign_lesions", "Malignant_lesions", "body_of_stomach_normal")
SPLIT_SIZES = {"train": 2077, "val": 427, "test": 576}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--splits", choices=tuple(SPLIT_SIZES), nargs="+", default=tuple(SPLIT_SIZES))
    parser.add_argument("--relations", action="store_true")
    args = parser.parse_args()
    donor, dataset, output = (p.resolve() for p in (args.source,args.dataset,args.output))
    output.mkdir(parents=True, exist_ok=False)
    # The packaged project owns its evaluator and model names, so isolate its import root.
    sys.path.insert(0, str(donor))
    os.chdir(donor)
    import evaluate

    expected = {}
    for line in (donor/"provenance/checkpoints.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        expected[path] = digest
    manifest_path = donor/"provenance/dataset_manifest.json"
    manifest = {(r["split"],r["path"]):r["sha256"] for r in json.loads(manifest_path.read_text())}
    files = {}
    for split in args.splits:
        paths, label = evaluate.load_test_data(dataset/split, CLASSES)
        if len(paths) != SPLIT_SIZES[split]:
            raise ValueError(f"Unexpected split {split}")
        for name in paths:
            path = Path(name)
            relative = path.relative_to(dataset/split).as_posix()
            if sha(path) != manifest[split,relative]:
                raise ValueError(f"Donor data disagreement for {split} {relative}")
        files[split] = paths,label
    commit = subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
    device = torch.device("cuda")
    for seed in (42,43,44):
        relative = f"checkpoints/seed{seed}/model_best.pth"
        weight = donor/relative
        digest = sha(weight)
        if digest != expected[relative]:
            raise ValueError(f"CLE checkpoint hash mismatch for {seed}")
        model = evaluate.load_model(str(weight), device, "cle_bicubic_bias", 3)
        norm_args = argparse.Namespace(weights=str(weight), norm_mean=None,norm_std=None,run_meta=None)
        mean,std,source = evaluate.resolve_norm(norm_args)
        transform = evaluate.build_transform(224,mean,std)
        bias = model.fitted_class_bias.detach().cpu().numpy()
        if args.relations:
            model.forward = super(type(model), model).forward
            bias = 0.
        for split,(paths,labels) in files.items():
            relation = []
            if args.relations:
                def capture(_layer, _inputs, features):
                    relation.append(features.float().mean((-2,-1)).cpu().numpy())

                hook = model.stages[2].register_forward_hook(capture)
            try:
                probs,_ = evaluate.run_inference(model,paths,transform,32,device)
            finally:
                if args.relations:
                    hook.remove()
            unbiased = np.log(probs.clip(1e-30))-bias
            note = dict(checkpoint=str(weight),checkpoint_sha256=digest,seed=seed,
                        split=split,model="cle_bicubic_bias",norm_source=source,
                        donor_git=commit,donor_dataset_manifest_sha256=sha(manifest_path),
                        all_images_matched_donor_manifest=True)
            extra = {"relation":np.concatenate(relation)} if args.relations else {}
            np.savez_compressed(output/f"seed{seed}_{split}.npz", logits=unbiased[:,None,:],
                                probabilities=probs, paths=paths, labels=labels, views=("raw",),
                                metadata=json.dumps(note), **extra)
            print(f"PASS seed {seed} {split}", flush=True)


if __name__ == "__main__":
    main()

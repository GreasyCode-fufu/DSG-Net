"""Verify archived ConvNeXt-T and DSG checkpoints against their shared protocol."""
import argparse
import json
from pathlib import Path

from consensus_manifest import sha256_file
from dsg_round2_views import EXPECTED_SIZE, SEEDS

CLASSIFICATION = Path("/home/login/data/cle/auto/codex/Classification")
CURRENT = Path("/home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1")
TRAIN_FIELDS = ("seed", "num_classes", "img_size", "loss", "batch_size", "max_epochs",
                "early_stop_patience", "learning_rate", "weight_decay", "num_workers",
                "protocol_version", "data_path_train", "data_path_val", "norm_source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = CLASSIFICATION / "datasets/cle_ac_v1"
    counts = {}
    for split, size in EXPECTED_SIZE.items():
        files = [dict((f.relative_to(p / split), f) for f in (p / split).glob("*/*.jpg"))
                 for p in (source, CURRENT)]
        left, right = files
        if left.keys() != right.keys() or len(left) != size:
            raise ValueError(f"Archived split names differ at {split}")
        mismatches = [str(k) for k in sorted(left) if sha256_file(left[k]) != sha256_file(right[k])]
        counts[split] = dict(rows=size, byte_mismatches=mismatches)
    matched = []
    for seed in SEEDS:
        under = CLASSIFICATION / "weights/cle_auto"
        baseline = under / f"M1_bl_s{seed}" / "convnext_tiny"
        alias = under / f"convnext_tiny_fixed_r{seed - 41}" / "convnext_tiny"
        dsg = under / f"DSG_oca_strip_s{seed}" / "convnext_tiny_cle_oca_strip"
        specs = [json.loads((folder / "run_meta.json").read_text()) for folder in (baseline, dsg)]
        fields = [{k:s[k] for k in TRAIN_FIELDS} for s in specs]
        if fields[0] != fields[1] or fields[0]["seed"] != seed:
            raise ValueError(f"Training provenance differs for seed {seed}")
        pretraining = {s["pretrained_load"]["checkpoint_sha256"] for s in specs}
        if len(pretraining) != 1:
            raise ValueError("Initialization checkpoint differs")
        fingerprints = [sha256_file(folder / "model_best.pth") for folder in (baseline, dsg, alias)]
        if fingerprints[0] != fingerprints[2]:
            raise ValueError("Archived ConvNeXt checkpoint aliases differ")
        matched.append(dict(seed=seed, fields=fields[0], imagenet_checkpoint_sha256=pretraining.pop(),
                            convnext_checkpoint=str(baseline / "model_best.pth"),
                            convnext_sha256=fingerprints[0], dsg_checkpoint=str(dsg / "model_best.pth"),
                            dsg_sha256=fingerprints[1], training_commits=[s["git_commit"] for s in specs]))
    args.output.write_text(json.dumps(dict(dataset_comparison=counts, pairs=matched), indent=2) + "\n")


if __name__ == "__main__":
    main()

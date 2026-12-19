"""Summarize fixed-view accuracy and learned DSG adapter strength without new fits."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.special import softmax

import evaluate
from consensus_manifest import sha256_file
from dsg_round2_fusion import ordered, read_bank
from dsg_round2_views import CLASSES, SEEDS
from dsg_round4_paired_policy import TURNS, pool


def properties(bank, train):
    target = bank["labels"]
    names = ("raw", "rot_m10", "rot_p10", "flip_h", *TURNS)
    logged = ordered(bank, names)
    scores = softmax(logged, axis=-1)
    decisions = scores.argmax(-1)
    output = {}
    for index, view in enumerate(names):
        stats = evaluate.compute_metrics(target, decisions[:, index], scores[:, index], 3, CLASSES)
        gained = (decisions[:,0] != target) & (decisions[:,index] == target)
        lost = (decisions[:,0] == target) & (decisions[:,index] != target)
        output[view] = dict(macro_f1=stats["macro_f1"], auc=stats["auc_roc_macro"],
                            recovered=int(gained.sum()), regressed=int(lost.sum()))
    ref = pool(train, ("raw",))[:, 0]
    center = ref.mean(0)
    scale = ref.std(0).clip(0.02) ** 0.5
    desc = (pool(bank, ("raw", *TURNS)) - center) / scale
    desc /= np.linalg.norm(desc,axis=-1,keepdims=True).clip(1e-8)
    correlations = (desc[:,0,None] * desc[:,1:]).sum(-1)
    output["orthogonal_diagnostics"] = dict(
        mean_centered_cosine=float(correlations.mean()),
        lowest_decile_centered_cosine=float(np.quantile(correlations, 0.1)),
        any_turn_correct_for_raw_errors=int(((decisions[:, 0] != target)
                                             & (decisions[:, -2:] == target[:, None]).any(1)).sum()),
    )
    return output


def parameters(folders):
    details = []
    for name, root in folders:
        for seed in SEEDS:
            path = root / "training" / name / f"seed{seed}" / name / "model_best.pth"
            test = root / name / f"seed{seed}" / "test" / "results.json"
            if not (path.is_file() and test.is_file()):
                continue
            info = json.loads(test.read_text())
            values = torch.load(path,map_location="cpu",weights_only=True)
            stats = {}
            for k, val in values.items():
                if k.endswith((".scale", ".r4_adapter.gain")):
                    array = val.float().abs()
                    stats[k] = dict(mean=float(array.mean()), maximum=float(array.max()),
                                    nonzero=int(array.count_nonzero()), count=array.numel())
            details.append(dict(model=name, seed=seed, root=str(root), macro_f1=info["macro_f1"],
                                checkpoint_sha256=sha256_file(path), gate_magnitudes=stats))
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = Path("runs/round4")
    archives = {
        "historical_convnext": (path/"historical_plain_train", path/"historical_plain_eval"),
        "r4_plain": (path/"r4_plain.bank/train", path/"r4_plain.bank/eval"),
        "r4_dsg": (path/"r4_dsg.bank/train", path/"r4_dsg.bank/eval"),
    }
    views = {}
    for name, (train_path, eval_path) in archives.items():
        results = {}
        for seed in SEEDS:
            if not all((eval_path/f"seed{seed}_{split}.npz").is_file() for split in ("val","test")):
                continue
            train = read_bank(train_path, seed, "train")
            data = {s:read_bank(eval_path,seed,s) for s in ("val","test")}
            if {z["metadata"]["checkpoint_sha256"] for z in (train,*data.values())} != {
                train["metadata"]["checkpoint_sha256"]
            }:
                raise ValueError("Orientation diagnostic checkpoint mismatch")
            results[seed] = {s:properties(b,train) for s,b in data.items()}
        views[name] = results
    groups = {"matched": ("r4_plain","r4_dsg","r4_oca","r4_dose","r4_joint","r4_dihedral",
                          "r4_dihedral_joint","r4_prior","r4_prior_joint"),
              "same_loader": ("r4_plain","r4_dsg","r4_joint"),
              "distillation": ("r4_distill_raw","r4_distill_turn","r4_distill_joint"),
              "equivariance": ("r4_equiv_control","r4_equiv_map","r4_equiv_joint")}
    magnitudes = parameters([(name,path/family) for family,names in groups.items() for name in names])
    args.output.write_text(json.dumps(dict(views=views, optimization_gate_magnitudes=magnitudes),indent=2)+"\n")
    for model, results in views.items():
        if len(results) == 3:
            mean_raw = mean(v["test"]["raw"]["macro_f1"] for v in results.values())
            mean_turn = mean(v["test"][q]["macro_f1"] for v in results.values() for q in TURNS)
            print(model, len(results), "%.5f/%.5f raw/turn macro-F1" % (mean_raw,mean_turn))
    print("Archived", len(magnitudes), "trained checkpoint gate profiles")


if __name__ == "__main__":
    main()

"""Train a DSG evidence head on clean and cross-class mixed feature neighborhoods."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F

from consensus_manifest import sha256_file
from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import ROTATION, read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS
from dsg_round3_companion import fit_companion, fuse
from dsg_round4_paired_policy import pool


@dataclass(frozen=True)
class Head:
    representation: str
    training_pairs: str
    threshold: float
    channel: str


def features(table, name, weights, training):
    stage3 = pool(table, ROTATION)
    stage4 = table["deep"]
    if training:
        stage3 = np.einsum("nvc,v->nc", stage3, weights)
        stage4 = np.einsum("nvc,v->nc", stage4, weights)
    else:
        stage3, stage4 = stage3[:,0], stage4[:,0]
    if name == "middle":
        return stage3
    return np.column_stack((stage3, stage4))


def pairing(x, y, mode):
    if mode in ("clean", "random"):
        return None
    z = F.normalize(x, dim=1)
    similarity = z @ z.T
    matches = y[:,None] != y
    if mode == "lesion":
        matches &= (y[:, None] < 2) & (y < 2)
    similarity.masked_fill_(~matches, -torch.inf)
    proposed = similarity.topk(8, dim=1).indices
    available = matches.any(1)
    return torch.where(available[:, None], proposed, torch.arange(len(x))[:, None])


def train_head(x, labels, mode, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    reference = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(labels)
    one_hot = F.one_hot(y, 3).float()
    matcher = pairing(reference, y, mode)
    signs = np.random.default_rng(seed)
    model = nn.Sequential(nn.LayerNorm(x.shape[1]), nn.Linear(x.shape[1], 96), nn.GELU(),
                          nn.Dropout(0.15), nn.Linear(96, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.035)
    for _ in range(26):
        for index in torch.randperm(len(x), generator=rng).split(128):
            values = reference[index]
            logits = model(values)
            loss = F.cross_entropy(logits, y[index], label_smoothing=0.018)
            if mode != "clean":
                if matcher is None:
                    partner = torch.randint(len(x), (len(index),), generator=rng)
                else:
                    partner = matcher[index, torch.randint(8, (len(index),), generator=rng)]
                portion = torch.from_numpy(signs.beta(0.55, 0.55, len(index)).astype(np.float32))[:, None]
                interpolated = values.lerp(reference[partner], portion)
                targets = one_hot[index].lerp(one_hot[partner], portion)
                loss = 0.55 * loss + 0.45 * F.cross_entropy(model(interpolated), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    logits = model(torch.as_tensor(x, dtype=torch.float32)).double().numpy()
    return softmax(logits, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2/multiview_embeddings"))
    parser.add_argument("--reference", type=Path, default=Path("audit/round3/selected/live"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(args.bank_root, seed, "train")
        inputs = {s:read_bank(args.bank_root, seed, s) for s in ("val","test")}
        old = {s:read_probabilities(args.reference, seed, s, bank) for s,bank in inputs.items()}
        source = history[seed]
        if {b["metadata"]["checkpoint_sha256"] for b in (train, *inputs.values())} != {
            source["checkpoint_sha256"]
        }:
            raise ValueError("Mixed ConvNeXt checkpoint in stage-three and stage-four embeddings")
        for b in inputs.values():
            if set(b["paths"]) & set(train["paths"]):
                raise ValueError("The gallery and evaluation share images")
        counts = {s:json.loads((args.reference / f"seed{seed}" / s / "results.json").read_text())[
                           "mean_views_per_image"] for s in inputs}
        location = args.output / "weights"
        location.mkdir(exist_ok=True)
        for representation in ("middle", "middle_deep"):
            weights = np.array(source["view_weights"])
            reference = features(train, representation, weights, True)
            center = reference.mean(0)
            scale = reference.std(0).clip(0.03)
            x = ((reference - center) / scale).clip(-7., 7.)
            test = {s:((features(b, representation, weights, False) - center) / scale).clip(-7., 7.)
                    for s,b in inputs.items()}
            for mode in ("clean", "random", "lesion", "nearest"):
                head = train_head(x, train["labels"], mode, seed)
                stored = location / f"seed{seed}_{representation}_{mode}.pth"
                torch.save(dict(state_dict=head.state_dict(), center=torch.from_numpy(center),
                                scale=torch.from_numpy(scale)), stored)
                fingerprint = sha256_file(stored)
                alternative = {s:predict(head, z) for s,z in test.items()}
                for threshold in (0.9, 0.97, 0.995, 1.01):
                    selected = {s:p.max(1) < threshold for s,p in old.items()}
                    for channel in ("normal", "subtype", "both"):
                        recipe = Head(representation, mode, threshold, channel)
                        key = f"{representation}_{mode}_{threshold:g}_{channel}"
                        alpha = fit_companion(old["val"], alternative["val"], selected["val"],
                                              inputs["val"]["labels"], channel)
                        params = dict(trust=alpha.tolist(), projector=str(stored),
                                      projector_sha256=fingerprint, train_sha256=train["sha256"])
                        for s,b in inputs.items():
                            probability = fuse(old[s], alternative[s], selected[s], alpha)
                            score = save_case(args.output / key / f"seed{seed}" / s, b, probability,
                                              recipe, params, counts[s])
                            rows.append(dict(recipe=key, seed=seed, split=s, **score))
        print("PASS mixup head", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

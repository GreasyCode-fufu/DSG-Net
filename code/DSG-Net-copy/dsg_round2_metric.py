"""Learn compact OCA metric spaces from the frozen train embeddings only."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from consensus_manifest import sha256_file
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import embedding_arrays, local_votes
from dsg_round2_memory import corrected, fit_weight, source_probabilities
from dsg_round2_views import SEEDS
from train_cle_fair import _subtype_of


@dataclass(frozen=True)
class MetricRecipe:
    embedding: str
    training: str
    neighbors: int
    mode: str
    library: str = "lesion"
    bandwidth: str = "adaptive"
    threshold: float = 0.995


def train_projection(x, group, subtype, mode, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    coarse = torch.as_tensor(group, dtype=torch.int64)
    fine = torch.as_tensor(subtype, dtype=torch.int64)
    projection = nn.Linear(x.shape[1], x.shape[1], bias=False)
    identity = torch.eye(x.shape[1])
    with torch.no_grad():
        projection.weight.copy_(identity)
    if mode == "identity":
        return projection.eval()
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=0.002, weight_decay=0.0)
    for _ in range(40):
        permutation = torch.randperm(len(x), generator=generator)
        for index in permutation.split(128):
            same_group = coarse[index, None] == coarse[index]
            if mode == "nested":
                same_subtype = fine[index, None] == fine[index]
                positive = 0.7 * same_subtype.float() + 0.3 * same_group.float()
            else:
                positive = same_group.float()
            diagonal = torch.eye(len(index), dtype=torch.bool)
            positive.masked_fill_(diagonal, 0.)
            embedding = F.normalize(projection(x[index]), dim=1)
            similarity = (embedding @ embedding.T) / 0.12
            denominator = similarity.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
            positive_sum = positive.sum(1)
            valid = positive_sum > 0
            numerator = (similarity * positive).sum(1)
            loss = (denominator[valid] - numerator[valid] / positive_sum[valid]).mean()
            loss += 0.10 * (projection.weight-identity).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return projection.eval()


@torch.inference_mode()
def mapped(projection, features):
    x = torch.as_tensor(features, dtype=torch.float32)
    return F.normalize(projection(x), dim=1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archive = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(args.embeddings, seed, "train")
        embeddings = {s:read_bank(args.embeddings, seed, s) for s in ("val", "test")}
        views = {s:read_bank(args.views, seed, s) for s in embeddings}
        for split in embeddings:
            if not np.array_equal(embeddings[split]["paths"], views[split]["paths"]):
                raise ValueError("Unmatched test/validation samples")
            if set(train["paths"]) & set(views[split]["paths"]):
                raise ValueError("The train gallery must be split-disjoint")
        if {b["metadata"]["checkpoint_sha256"] for b in (train, *embeddings.values(), *views.values())} != {
            archive[seed]["checkpoint_sha256"]
        }:
            raise ValueError("Feature checkpoint mismatch")
        base = {s:source_probabilities(bank, archive[seed])["round1"] for s, bank in views.items()}
        train_lesion = train["labels"] < 2
        fine = np.array([_subtype_of(name) for name in train["paths"]])
        if (fine < 0).any():
            raise ValueError("Unrecognized train subtype")
        for embedding in ("mean", "middle"):
            vectors = embedding_arrays(train, embeddings, embedding, "pca", seed)
            reference = vectors["val"][0]
            for training in ("identity", "coarse", "nested"):
                projection = train_projection(reference[train_lesion], train["labels"][train_lesion],
                                              fine[train_lesion], training, seed)
                weight_dir = args.output/"projectors"/f"seed{seed}"
                weight_dir.mkdir(parents=True, exist_ok=True)
                weight_path = weight_dir/f"{embedding}_{training}.pth"
                torch.save(projection.state_dict(), weight_path)
                checksum = sha256_file(weight_path)
                gallery = mapped(projection, reference)
                query = {s:mapped(projection, x[1]) for s, x in vectors.items()}
                for k in (12, 24, 36):
                    for mode in ("subtype", "log"):
                        recipe = MetricRecipe(embedding, training, k, mode)
                        name = f"{embedding}_{training}_{k}_{mode}"
                        neighbor = {s:local_votes(gallery, q, train["labels"], recipe) for s, q in query.items()}
                        alpha = fit_weight(base["val"][0], neighbor["val"], views["val"]["labels"], recipe)
                        state = dict(alpha=alpha, train_sha256=train["sha256"],
                                     projector=str(weight_path), projector_sha256=checksum)
                        for s, bank in views.items():
                            p, count = base[s]
                            prediction = corrected(p, neighbor[s], alpha, recipe)
                            score = save_case(args.output/name/f"seed{seed}"/s, bank, prediction,
                                              recipe, state, count)
                            rows.append(dict(recipe=name, seed=seed, split=s, **score))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

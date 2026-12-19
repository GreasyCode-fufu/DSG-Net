"""Learn a constrained OCA retrieval metric using only difficult training neighbors."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from consensus_manifest import sha256_file
from dsg_round2_consistency import load_relations
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import source_probabilities, standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import gallery, query, tensors
from dsg_round2_views import SEEDS


@dataclass(frozen=True)
class Metric:
    target: str
    strength: float
    neighbors: int = 36
    bandwidth: str = "adaptive"


class Projection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, 32, bias=False)
        self.restore = nn.Linear(32, channels, bias=False)
        nn.init.zeros_(self.restore.weight)

    def forward(self, x):
        return F.normalize(x + self.restore(self.reduce(x)), dim=-1)


def train_metric(reference, labels, teacher, weight, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(reference.astype(np.float32))
    y = torch.as_tensor(labels)
    base = x @ x.T
    base.fill_diagonal_(-torch.inf)
    same = y[:, None] == y
    positives = base.masked_fill(~same, -torch.inf).topk(16).indices
    negatives = base.masked_fill(same, -torch.inf).topk(16).indices
    neighbors = torch.cat((positives, negatives), dim=1)
    original = base.gather(1, neighbors)
    target = (original[:, :16] / 0.12).softmax(1)
    if weight:
        teacher = F.normalize(torch.from_numpy(teacher.astype(np.float32)), dim=-1)
        teacher_edges = (teacher[:, None] * teacher[neighbors[:, :16]]).sum(-1)
        target = (1 - weight) * target + weight * (teacher_edges / 0.12).softmax(1)
    local_target = F.pad(target, (0, 16))
    projector = Projection(x.shape[1])
    opt = torch.optim.AdamW(projector.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(24):
        for batch in torch.randperm(len(x), generator=rng).split(96):
            p = projector(x[batch])
            nearby = projector(x[neighbors[batch]])
            similarity = (p[:, None] * nearby).sum(dim=-1)
            loss = -(F.log_softmax(similarity / 0.10, dim=1) * local_target[batch]).sum(1).mean()
            loss += 3.0 * (similarity - original[batch]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return projector.eval()


@torch.inference_mode()
def encode(project, vectors):
    return project(torch.from_numpy(vectors.astype(np.float32))).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = args.bank_root
    history = {s["seed"]: s for s in json.loads(
        Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(root / "multiview_embeddings", seed, "train")
        donor = read_bank(root / "cle_teacher", seed, "train")
        if not donor["metadata"].get("all_images_matched_donor_manifest"):
            raise ValueError("Donor training provenance is incomplete")
        relations, relation_sha = load_relations(root, seed, donor["metadata"]["checkpoint_sha256"])
        if set(relations) != {str(Path(p).resolve()) for p in train["paths"]}:
            raise ValueError("Teacher relation features must match the training files exactly")
        old, features = {}, {}
        anchor = history[seed]
        weights = np.array(anchor["view_weights"])
        lesion = train["labels"] < 2
        labels = train["labels"][lesion]
        train_descriptor = gallery(tensors(train), "weighted", weights)
        teacher = np.stack([relations[str(Path(p).resolve())] for p in train["paths"][lesion]])
        initial, base = {}, {}
        reference = None
        for split in ("val", "test"):
            bank = old[split] = read_bank(root / "original", seed, split)
            multiple = read_bank(root / "multiview_embeddings", seed, split)
            if {b["metadata"]["checkpoint_sha256"] for b in (train, multiple, bank)} != {
                anchor["checkpoint_sha256"]
            }:
                raise ValueError("Query and gallery weights are different")
            if not (np.array_equal(bank["paths"], multiple["paths"])
                    and np.array_equal(bank["labels"], multiple["labels"])
                    and not set(bank["paths"]) & set(train["paths"])):
                raise ValueError("Query and gallery samples do not match split provenance")
            raw = query(tensors(multiple), "views", weights, bank)
            reference, features[split] = standardized(train_descriptor, raw)
            initial[split] = features[split] @ reference[lesion].T
            base[split] = source_probabilities(bank, anchor)["round1"]
        reference = reference[lesion]
        for kind, teacher_share in (("hard_neighborhood", 0.0), ("relational", 0.55)):
            projector = train_metric(reference, labels, teacher, teacher_share, seed)
            path = args.output / "weights" / f"seed{seed}_{kind}.pth"
            path.parent.mkdir(exist_ok=True)
            torch.save(projector.state_dict(), path)
            fingerprint = sha256_file(path)
            encoded = encode(projector, reference)
            learned = {s: encode(projector, x) @ encoded.T for s, x in features.items()}
            for strength in (0.15, 0.35, 0.65, 1.0):
                for k in (24, 36):
                    recipe = Metric(kind, strength, k)
                    alias = f"{kind}_{strength:g}_{k}"
                    votes = {s: votes_from_similarity((1 - strength) * orig + strength * learned[s],
                                                     labels, recipe)
                             for s, orig in initial.items()}
                    gate = Gate("overall", 0.995, "fixed", k)
                    fitted = fit(base["val"][0], votes["val"], old["val"]["labels"], gate)
                    for s, bank in old.items():
                        p, count = base[s]
                        estimate, _ = apply(p, votes[s], fitted, gate)
                        meta = dict(train_sha256=train["sha256"], projector_sha256=fingerprint,
                                    relation_train_sha256=relation_sha if teacher_share else None,
                                    projector=str(path), trust=fitted.tolist())
                        score = save_case(args.output / alias / f"seed{seed}" / s, bank,
                                          estimate, recipe, meta, count)
                        rows.append(dict(recipe=alias, seed=seed, split=s, **score))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

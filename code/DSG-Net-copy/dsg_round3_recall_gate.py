"""Use original-view OCA evidence to recover high-confidence DSG disagreements."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, ordered, read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_multiview_memory import gallery, tensors
from dsg_round2_views import SEEDS
from dsg_round3_graph import Graph, rerank, train_graph


@dataclass(frozen=True)
class Recall:
    minimum_vote: float
    min_probability: float
    extra_mode: str
    branch: str
    recall: str
    neighbors: int = 36
    bandwidth: str = "adaptive"


def recall_mask(p, local, score, recipe):
    original = p.argmax(1)
    neighbor = local.argmax(1)
    disagreement = (local.max(1) >= recipe.minimum_vote) & (neighbor != original)
    if recipe.recall == "lesion":
        disagreement &= (original < 2) & (neighbor < 2)
    elif recipe.recall == "supported":
        selected = np.arange(len(score)), neighbor
        disagreement &= score[selected] >= 0.45
    return disagreement & (p.max(1) < recipe.min_probability) & (p.max(1) >= 0.995)


def properties(tr, banks, views, weights):
    training = gallery(tensors(tr), "weighted", weights)
    labels = tr["labels"]
    specs = Graph("cosine", 48, 0., "fixed")
    pieces = {}
    for split, b in banks.items():
        volume = tensors(b)
        p = softmax(ordered(views[split], ROTATION), axis=2)
        gallery_descriptors, first = standardized(training, volume[:, 0])
        _, mixed = standardized(training, np.einsum("nvc,v->nc", volume, weights))
        initial_scores = first @ gallery_descriptors.T
        initial_votes = votes_from_similarity(initial_scores, labels, specs)
        class_similarity = np.stack([initial_scores[:, labels == c].max(1) for c in range(3)], axis=1)
        lesion = labels < 2
        ref = gallery_descriptors[lesion]
        near, far = initial_scores[:, lesion], mixed @ ref.T
        pieces[split] = dict(prob=p, neighbors=initial_votes, confidence=class_similarity,
                             raw_similarity=near, all_similarity=far)
    return pieces, labels[labels < 2], train_graph(gallery_descriptors[labels < 2], 48)


def stage(pieces, weights, calibration, recipe, label, graph):
    initial = pieces["prob"][:, 0]
    uncertain = initial.max(1) < 0.995
    recovered = recall_mask(initial, pieces["neighbors"], pieces["confidence"], recipe)
    active = uncertain | recovered
    mixed = np.einsum("nvc,v->nc", pieces["prob"], weights)
    p = np.where(active[:, None], mixed, initial)
    if recipe.extra_mode == "conditional":
        # Recall only changes the relevant subtype ratio for already high-confidence lesion cases.
        keep_normal = recovered & (initial.argmax(1) < 2)
        p[keep_normal, :2] *= (initial[keep_normal, :2].sum(1)
                                / p[keep_normal, :2].sum(1))[:, None]
        p[keep_normal, 2] = initial[keep_normal, 2]
    p = apply_subtype(p, calibration)
    score = np.where(active[:, None], pieces["all_similarity"], pieces["raw_similarity"])
    graph_spec = Graph(recipe.branch, 48, 0.035 if recipe.branch == "reciprocal" else 0., "fixed")
    score = rerank(score, graph, graph_spec)
    votes = votes_from_similarity(score, label, recipe)
    return p, votes, float(1 + 3 * active.mean()), recovered


def cases():
    for k in ("all", "lesion", "supported"):
        for vote in (0.68, 0.82):
            for p in (0.999, 1.01):
                for extra in ("whole", "conditional"):
                    for branch in ("cosine", "reciprocal"):
                        tag = f"{k}_{vote:g}_{p:g}_{extra}_{branch}"
                        yield tag, Recall(vote, p, extra, branch, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-root", type=Path, default=Path("runs/round2"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        anchor = history[seed]
        root = args.bank_root
        train = read_bank(root / "multiview_embeddings", seed, "train")
        val_test = {s:read_bank(root / "multiview_embeddings", seed, s) for s in ("val","test")}
        bank = {s:read_bank(root / "original", seed, s) for s in val_test}
        bundle = (train, *val_test.values(), *bank.values())
        if {x["metadata"]["checkpoint_sha256"] for x in bundle} != {anchor["checkpoint_sha256"]}:
            raise ValueError("The evaluation and gallery checkpoints do not match")
        for s, b in bank.items():
            if (not np.array_equal(b["paths"], val_test[s]["paths"])
                    or not np.array_equal(b["labels"], val_test[s]["labels"])
                    or set(b["paths"]) & set(train["paths"])):
                raise ValueError("Mismatched or overlapping input splits")
        weights = np.array(anchor["view_weights"])
        calibration = anchor["subtype_parameters"]
        evidence, labels, context = properties(train, val_test, bank, weights)
        for name, spec in cases():
            results = {s:stage(data, weights, calibration, spec, labels, context)
                       for s, data in evidence.items()}
            gate = Gate("overall", 0.995, "fixed")
            val_p, val_vote, _, _ = results["val"]
            alpha = fit(val_p, val_vote, bank["val"]["labels"], gate)
            for s, raw in bank.items():
                p, votes, count, recovered = results[s]
                tuned, _ = apply(p, votes, alpha, gate)
                meta = dict(trust=alpha.tolist(), recalled=int(recovered.sum()),
                            train_sha256=train["sha256"], calibration=calibration)
                metrics = save_case(args.output / name / f"seed{seed}" / s, raw, tuned, spec, meta, count)
                rows.append(dict(recipe=name, seed=seed, split=s, **metrics))
        print("PASS", seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

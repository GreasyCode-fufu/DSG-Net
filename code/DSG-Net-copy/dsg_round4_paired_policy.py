"""Evaluate the same view and stage-three gallery policy for ConvNeXt and DSG."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, fit_subtype, ordered, read_bank, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round3_orthogonal import fit_share, mix
from fit_dsg_views import fit_gated_rotation

TURNS = ("quarter_turn", "three_quarter_turn")
ARCHIVED = Path("docs/DSG_TUNING_SELECTION.json")


@dataclass(frozen=True)
class Policy:
    model: str
    use_rotation: bool
    use_turns: bool
    use_gallery: bool


@dataclass(frozen=True)
class Neighbors:
    neighbors: int = 36
    bandwidth: str = "adaptive"


def pool(b, views):
    order = b["views"].tolist()
    positions = [order.index(v) for v in views]
    return b["middle"][:, positions, :b["middle"].shape[-1] // 2]


def read_inputs(train_root, base_root, eval_root, seed):
    reference = read_bank(train_root, seed, "train")
    base = {s: read_bank(base_root, seed, s) for s in ("val", "test")}
    alt = {s: read_bank(eval_root, seed, s) for s in base}
    checksum = reference["metadata"]["checkpoint_sha256"]
    for split, b in base.items():
        for candidate in (b, alt[split]):
            if candidate["metadata"]["checkpoint_sha256"] != checksum:
                raise ValueError("Gallery and query weights differ")
            if not (np.array_equal(b["paths"], candidate["paths"])
                    and np.array_equal(b["labels"], candidate["labels"])):
                raise ValueError("Evaluation bank rows differ")
        if set(b["paths"]) & set(reference["paths"]):
            raise ValueError("Gallery contains an evaluation image")
    return reference, base, alt


def rough_outputs(regular, alternate, weights):
    probabilities = softmax(ordered(regular, ROTATION), axis=2)
    base = probabilities[:, 0]
    description = pool(regular, ROTATION)
    stage_one = base.max(1) < 0.995
    mixed = np.einsum("nvc,v->nc", probabilities, weights)
    stage_one_p = np.where(stage_one[:, None], mixed, base)
    calibration_views = np.where((base.max(1) < 0.99)[:, None], mixed, base)
    rotated = np.einsum("nvc,v->nc", description, weights)
    descriptor = np.where(stage_one[:, None], rotated, description[:, 0])
    stage_two = stage_one_p.max(1) < 0.97
    return dict(raw=base, p=stage_one_p, calibration_views=calibration_views, descriptor=descriptor, use_turn=stage_two,
                turn_probability=softmax(ordered(alternate, TURNS), axis=2).mean(1),
                turn_descriptor=pool(alternate, TURNS).mean(1), rotation_calls=3 * int(stage_one.sum()))


def evaluate_pair(model, source, bank, turns, historical):
    labels = bank["val"]["labels"]
    valid_logits = softmax(ordered(bank["val"], ROTATION), axis=2)
    weights = np.array(historical["view_weights"] if historical else
                       fit_gated_rotation(valid_logits, labels)["rotate_shared"])
    evidence = {s: rough_outputs(b, turns[s], weights) for s, b in bank.items()}
    val = evidence["val"]
    calibration = (historical["subtype_parameters"] if historical else
                   fit_subtype(val["calibration_views"], labels).tolist())
    share = fit_share(val["p"], val["turn_probability"], val["use_turn"], labels, calibration, 0.5)
    train = np.einsum("nvc,v->nc", pool(source, ROTATION), weights)
    keep = source["labels"] < 2
    training_labels = source["labels"][keep]
    results = {}
    for use_turn, label in ((False, "rotate"), (True, "turns")):
        corrected, votes, counts = {}, {}, {}
        w = share if use_turn else 0.0
        for s, v in evidence.items():
            fused = mix(v["p"], v["turn_probability"], v["use_turn"], w)
            descriptors = mix(v["descriptor"], v["turn_descriptor"], v["use_turn"], w)
            corrected[s] = apply_subtype(fused, calibration)
            reference, query = standardized(train, descriptors)
            scores = query @ reference[keep].T
            votes[s] = votes_from_similarity(scores, training_labels, Neighbors())
            additional = 2 * int(v["use_turn"].sum()) if w else 0
            counts[s] = 1 + (v["rotation_calls"] + additional) / len(fused)
        gate = Gate("overall", 0.995, "fixed")
        confidence = fit(corrected["val"], votes["val"], labels, gate)
        with_gallery = {s: apply(p, votes[s], confidence, gate)[0] for s, p in corrected.items()}
        meta = dict(view_weights=weights.tolist(), turn_share=w, validation_calibration=calibration,
                    gallery_trust=confidence.tolist(), train_gallery_sha256=source["sha256"])
        results[label] = Policy(model, True, use_turn, False), corrected, counts, meta
        results[label + "_gallery"] = Policy(model, True, use_turn, True), with_gallery, counts, meta
    results["raw"] = (Policy(model, False, False, False), {s:x["raw"] for s,x in evidence.items()},
                      {s:1. for s in bank}, {})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("train_root", type=Path)
    parser.add_argument("base_root", type=Path)
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archived-dsg-calibration", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archive = {r["seed"]:r for r in json.loads(ARCHIVED.read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train, bank, turns = read_inputs(args.train_root, args.base_root, args.eval_root, seed)
        historical = archive[seed] if args.archived_dsg_calibration else None
        if historical and historical["checkpoint_sha256"] != train["metadata"]["checkpoint_sha256"]:
            raise ValueError("Archived calibration from a different checkpoint")
        fitted = evaluate_pair(args.name, train, bank, turns, historical)
        for name, (policy, probabilities, visits, meta) in fitted.items():
            for split, b in bank.items():
                result = save_case(args.output / name / f"seed{seed}" / split, b, probabilities[split],
                                   policy, meta, visits[split])
                rows.append(dict(recipe=name, seed=seed, split=split, **result))
        print("PASS", args.name, seed, flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

"""Build train-only, leave-one-out teachers from the verified DSG view policy."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, ordered, read_bank
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply
from dsg_round2_views import SEEDS
from dsg_round4_paired_policy import Neighbors, rough_outputs, TURNS, pool
from dsg_round3_orthogonal import mix

TEACHERS = Path("runs/round4/train_teachers")
HISTORY = Path("docs/DSG_TUNING_SELECTION.json")
FIT = Path("audit/round3/selected/orthogonal_fit")


def teachers(train, extra, history, settings):
    labels = train["labels"]
    lesion = labels < 2
    if (not np.array_equal(train["paths"], extra["paths"])
            or not np.array_equal(labels, extra["labels"])
            or {train["metadata"]["checkpoint_sha256"],extra["metadata"]["checkpoint_sha256"]} != {
                history["checkpoint_sha256"]
            }):
        raise ValueError("Training caches have different rows or weights")
    weights = np.asarray(history["view_weights"])
    share, trust = settings["view_share"], settings["trust"]
    v = rough_outputs(train, extra, weights)
    posterior = apply_subtype(mix(v["p"], v["turn_probability"], v["use_turn"], share),
                              history["subtype_parameters"])
    desc = mix(v["descriptor"], v["turn_descriptor"], v["use_turn"], share)
    original = pool(train, ROTATION)
    gallery = np.einsum("nvc,v->nc", original, weights)
    reference, probe = standardized(gallery, desc)
    similarity = probe @ reference[lesion].T
    similarity[np.flatnonzero(lesion), np.arange(lesion.sum())] = -np.inf
    neighbor = votes_from_similarity(similarity, labels[lesion], Neighbors())
    final, _ = apply(posterior, neighbor, trust, Gate("overall", 0.995, "fixed"))
    four_view = softmax(ordered(train, ROTATION), axis=-1)
    two_turns = softmax(ordered(extra, TURNS), axis=-1)
    # On clean training data most predictions already saturate. Compute a second
    # target after equal mixing for the transformed training view only.
    soft = 0.75 * four_view.mean(1) + 0.25 * two_turns.mean(1)
    final = 0.75 * final + 0.25 * soft
    return four_view[:,0], final


def load_teacher(folder, seed, expected, raw_only):
    bank = read_bank(folder, seed, "train")
    metadata = bank["metadata"]
    if metadata["checkpoint_sha256"] != expected or not metadata["leave_one_out"]:
        raise ValueError("Unverified teacher or training targets")
    logits = bank["logits"][:, 0 if raw_only else 1]
    probs = softmax(logits, axis=1)
    cached = {str(Path(p).resolve()):(row,int(label))
              for p,row,label in zip(bank["paths"],probs,bank["labels"],strict=True)}
    return cached, dict(teacher_sha256=bank["sha256"], teacher_policy=bank["views"][0 if raw_only else 1].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extra", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    history = {r["seed"]:r for r in json.loads(HISTORY.read_text())["seeds"]}
    for seed in SEEDS:
        training = read_bank(Path("runs/round2/multiview_embeddings"), seed, "train")
        extra = read_bank(args.extra, seed, "train")
        parameters = json.loads((FIT / f"seed{seed}" / "val" / "provenance.json").read_text())
        if parameters["parameters"]["train_sha256"] != training["sha256"]:
            raise ValueError("Round-three gallery checkpoint mismatched")
        if parameters["checkpoint_sha256"] != history[seed]["checkpoint_sha256"]:
            raise ValueError("Round-three parameter provenance mismatched")
        raw, final = teachers(training, extra, history[seed], parameters["parameters"])
        metadata = dict(**training["metadata"], leave_one_out=True,
                        training_gallery_sha256=training["sha256"], orthogonal_train_sha256=extra["sha256"])
        file = args.output / f"seed{seed}_train.npz"
        np.savez_compressed(file, paths=training["paths"], labels=training["labels"],
                            logits=np.log(np.stack((raw,final), axis=1).clip(1e-12)),
                            views=("raw_teacher", "orthogonal_loo_teacher"), metadata=json.dumps(metadata))
        print("PASS train only", seed, len(raw), flush=True)


if __name__ == "__main__":
    main()

"""Train frozen-feature probes with coarse and pathology-subtype supervision."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_memory import corrected, fit_weight, source_probabilities, standardized
from dsg_round2_views import SEEDS
from train_cle_fair import _subtype_of

SUBTYPE_TO_COARSE = np.array([0, 0, 2, 1, 1])


@dataclass(frozen=True)
class Probe:
    embedding: str
    supervision: str
    classifier: str
    base: str
    mode: str
    threshold: float = 0.995


def feature_bank(bank, family):
    middle = bank["middle"]
    mean, spread = np.split(middle, 2, axis=1)
    return {"mean": mean, "spread": spread, "middle": middle, "deep": bank["deep"]}[family]


def train_probe(train, feature, method, supervision, seed):
    target = train["labels"]
    if supervision == "subtype":
        target = np.array([_subtype_of(path) for path in train["paths"]])
        if min(target) < 0 or not np.array_equal(SUBTYPE_TO_COARSE[target], train["labels"]):
            raise ValueError("Training pathology names do not align with the coarse training classes")
    if method == "logistic":
        estimator = LogisticRegression(C=8, max_iter=1000, random_state=seed)
    elif method == "kernel":
        estimator = CalibratedClassifierCV(SVC(C=5, kernel="rbf", gamma=2.5, random_state=seed),
                                         method="sigmoid", cv=3)
    else:
        raise ValueError(method)
    return estimator.fit(feature, target)


def train_auxiliary(train, embeddings, family, method, supervision, seed):
    vectors = {s:standardized(feature_bank(train, family), feature_bank(b, family))
               for s, b in embeddings.items()}
    estimator = train_probe(train, vectors["val"][0], method, supervision, seed)
    probability = {s:estimator.predict_proba(x[1]) for s, x in vectors.items()}
    if supervision == "subtype":
        aggregation = np.eye(3)[SUBTYPE_TO_COARSE[estimator.classes_]]
        probability = {s:p @ aggregation for s, p in probability.items()}
    return probability


def cases():
    for family in ("mean", "spread", "middle", "deep"):
        for supervision in ("coarse", "subtype"):
            for method in ("logistic", "kernel"):
                for base in ("single", "round1"):
                    name = f"{family}_{supervision}_{method}_{base}"
                    yield name, Probe(family, supervision, method, base, "subtype")
                    if family in ("middle", "deep"):
                        yield f"{name}_log", Probe(family, supervision, method, base, "log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding_bank", type=Path)
    parser.add_argument("view_bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {x["seed"]: x for x in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    rows = []
    for seed in SEEDS:
        train = read_bank(args.embedding_bank, seed, "train")
        embeddings = {s:read_bank(args.embedding_bank, seed, s) for s in ("val", "test")}
        views = {s:read_bank(args.view_bank, seed, s) for s in embeddings}
        for s in views:
            if (not np.array_equal(views[s]["paths"], embeddings[s]["paths"])
                    or not np.array_equal(views[s]["labels"], embeddings[s]["labels"])
                    or set(train["paths"]) & set(views[s]["paths"])):
                raise ValueError(f"Different splits for seed {seed} {s}")
        digests = {b["metadata"]["checkpoint_sha256"] for b in [train, *views.values(), *embeddings.values()]}
        if digests != {archived[seed]["checkpoint_sha256"]}:
            raise ValueError(f"Different checkpoints for seed {seed}")
        base = {s:source_probabilities(bank, archived[seed]) for s, bank in views.items()}
        probes = {}
        for name, recipe in cases():
            key = recipe.embedding, recipe.classifier, recipe.supervision
            if key not in probes:
                probes[key] = train_auxiliary(train, embeddings, *key, seed)
            alternate = probes[key]
            alpha = fit_weight(base["val"][recipe.base][0], alternate["val"],
                               views["val"]["labels"], recipe)
            params = {"alpha": alpha, "embedding_train_sha256": train["sha256"],
                      "embedding_val_sha256": embeddings["val"]["sha256"]}
            for s, bank in views.items():
                p, counts = base[s][recipe.base]
                result = corrected(p, alternate[s], alpha, recipe)
                outputs = save_case(args.output/name/f"seed{seed}"/s, bank, result, recipe, params, counts)
                rows.append(dict(recipe=name, seed=seed, split=s, **outputs))
        print(f"PASS seed {seed}", flush=True)
    write_ranking(args.output, rows)


if __name__ == "__main__":
    main()

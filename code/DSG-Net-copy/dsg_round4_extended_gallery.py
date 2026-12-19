"""Test wider and adaptive class-balanced neighborhoods on one-pass DSG features."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ordered, save_case, write_ranking
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round4_paired_policy import pool, read_inputs


@dataclass(frozen=True)
class ExtendedGallery:
    maximum: int
    support_radius: float
    balance: float
    minimum: int = 24


def neighborhood(scores, maximum):
    positions = np.argpartition(-scores, maximum - 1, axis=1)[:, :maximum]
    ranked = np.take_along_axis(scores, positions, axis=1)
    order = np.argsort(-ranked, axis=1, kind="stable")
    return np.take_along_axis(ranked,order,axis=1), np.take_along_axis(positions,order,axis=1)


def vote(rank, choices, labels, recipe):
    delta = rank[:,:1] - rank
    if recipe.support_radius:
        count = np.clip((delta <= recipe.support_radius).sum(1),recipe.minimum,recipe.maximum)
    else:
        count = np.full(len(rank),recipe.maximum)
    use = np.arange(rank.shape[1]) < count[:,None]
    spread = np.take_along_axis(delta,(count-1)[:,None],axis=1)
    temperature = np.clip(0.5*spread,0.012,0.08)
    classes = labels[choices]
    weights = softmax(np.where(use,-delta/temperature,-np.inf),axis=1)
    weights /= np.bincount(labels)[classes] ** recipe.balance
    ratio = (weights * (classes == 1)).sum(1) / weights.sum(1)
    return 0.98 * np.column_stack((1-ratio,ratio,np.zeros(len(ratio)))) + 0.02/3


def variants():
    for maximum in (42,54,72,90,108):
        for radius in (0.,0.065,0.11):
            for balance in (0.25,0.5,0.75):
                label = f"raw_{maximum}_radius{radius:g}_balance{balance:g}"
                yield label, ExtendedGallery(maximum,radius,balance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in SEEDS:
        train,data,_ = read_inputs(args.bank/"train",args.bank/"eval",args.bank/"eval",seed)
        reference = pool(train,("raw",))[:,0]
        selected = train["labels"]<2
        labels = train["labels"][selected]
        probabilities = {s:softmax(ordered(b,("raw",))[:,0],axis=1) for s,b in data.items()}
        similarities = {}
        for s,b in data.items():
            vectors = pool(b,("raw",))[:,0]
            a,q = standardized(reference,vectors)
            similarities[s] = q @ a[selected].T
        for name,recipe in variants():
            annotation = {s:vote(*neighborhood(scores,recipe.maximum),labels,recipe)
                          for s,scores in similarities.items()}
            gate = Gate("overall",0.995,"fixed",recipe.maximum)
            alpha = fit(probabilities["val"],annotation["val"],data["val"]["labels"],gate)
            for s,b in data.items():
                p = apply(probabilities[s],annotation[s],alpha,gate)[0]
                params = dict(gallery_trust=alpha.tolist(),train_sha256=train["sha256"])
                score = save_case(args.output/name/f"seed{seed}"/s,b,p,recipe,params,1.)
                rows.append(dict(recipe=name,seed=seed,split=s,**score))
        print("PASS wider DSG gallery",seed,flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

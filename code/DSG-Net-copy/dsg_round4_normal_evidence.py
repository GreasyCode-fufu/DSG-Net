"""Refine the normal-versus-lesion boundary of an improved single-forward DSG."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from dsg_round2_calibration import read_probabilities
from dsg_round2_fusion import save_case, write_ranking
from dsg_round2_memory import standardized
from dsg_round2_views import SEEDS
from dsg_round3_coarse import Coarse, correct, evidence, fit_coarse
from dsg_round4_paired_policy import pool, read_inputs


@dataclass(frozen=True)
class NormalReadout:
    features: str
    method: str
    size: float
    margin: float


def scores(train, query, labels, mode, hyper):
    if mode == "density":
        return {s:evidence(q @ train.T,labels,Coarse("raw","density",int(hyper),0.))
                for s,q in query.items()}, None
    if mode == "vote":
        return {s:evidence(q @ train.T,labels,Coarse("raw","vote",int(hyper),0.))
                for s,q in query.items()}, None
    classifier = LogisticRegression(C=hyper, class_weight="balanced", max_iter=500)
    classifier.fit(train, labels==2)
    state = dict(coefficients=classifier.coef_.flatten().tolist(),
                 intercept=classifier.intercept_.tolist())
    return {s:classifier.decision_function(q) for s,q in query.items()},state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--alternative-bank",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in SEEDS:
        reference = json.loads((args.baseline/f"seed{seed}"/"val"/"provenance.json").read_text())
        digest = reference["checkpoint_sha256"]
        for root in (args.bank,args.alternative_bank):
            if root is None:
                continue
            train,data,_ = read_inputs(root/"train",root/"eval",root/"eval",seed)
            if train["metadata"]["checkpoint_sha256"] == digest:
                break
        else:
            raise ValueError("Normal evidence must come from the same checkpoint")
        previous = {s:read_probabilities(args.baseline,seed,s,b) for s,b in data.items()}
        labels = data["val"]["labels"]
        layers = {
            "middle":(pool(train,("raw",))[:,0],{s:pool(b,("raw",))[:,0] for s,b in data.items()}),
            "deep":(train["deep"][:,0],{s:b["deep"][:,0] for s,b in data.items()}),
        }
        spaces = {}
        for kind,(reference,probes) in layers.items():
            a,_ = standardized(reference,reference)
            channels = {s:standardized(reference,q)[1] for s,q in probes.items()}
            spaces[kind] = a,channels
        (a,q),(b,p) = spaces["middle"],spaces["deep"]
        spaces["joint"] = np.column_stack((a,b))/np.sqrt(2.), {
            s:np.column_stack((q[s],p[s]))/np.sqrt(2.) for s in data
        }
        for features,(reference,queries) in spaces.items():
            for mode,sizes in (("vote",(24,54)),("density",(24,54)),("linear",(0.3,3.))):
                for k in sizes:
                    new,model = scores(reference,queries,train["labels"],mode,k)
                    for margin in (1.25,3.,5.):
                        recipe = NormalReadout(features,mode,k,margin)
                        name = f"{features}_{mode}_{k:g}_margin{margin:g}"
                        weight = fit_coarse(previous["val"],new["val"],labels,margin)
                        for s,b in data.items():
                            result,_ = correct(previous[s],new[s],weight,margin)
                            meta = dict(weight=weight, train_sha256=train["sha256"], fitted_classifier=model,
                                        baseline=str(args.baseline))
                            stat = save_case(args.output/name/f"seed{seed}"/s,b,result,recipe,meta,1.)
                            rows.append(dict(recipe=name,seed=seed,split=s,**stat))
        print("PASS normal readout",seed,flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

"""Combine new DSG checkpoints with train galleries using only one backbone pass."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, fit_subtype, ordered, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round3_graph import Graph, rerank, train_graph
from dsg_round4_paired_policy import pool, read_inputs
from fit_dsg_views import fit_gated_rotation


@dataclass(frozen=True)
class OnePass:
    reference: str
    depth: str
    calibrated: bool
    neighbors: int
    reciprocal: bool
    bandwidth: str = "adaptive"


def cases():
    for reference in ("raw","weighted"):
        for depth in ("middle","blend"):
            for calibrated in (False, True):
                for size in (24,36,54):
                    for graph in (False,True):
                        name = f"{reference}_{depth}_cal{int(calibrated)}_{size}_graph{int(graph)}"
                        yield name, OnePass(reference,depth,calibrated,size,graph)


def choose(bank, variant, weights):
    shape = bank.shape
    if len(shape) == 2:
        return bank
    if variant == "weighted":
        return np.einsum("nvc,v->nc",bank,weights)
    return bank[:,0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in SEEDS:
        library,data,_ = read_inputs(args.banks/"train",args.banks/"eval",args.banks/"eval",seed)
        raw = {s:softmax(ordered(v,("raw",))[:,0],axis=1) for s,v in data.items()}
        labels = library["labels"]
        lesion = labels < 2
        calibration = fit_subtype(raw["val"],data["val"]["labels"])
        val = softmax(ordered(data["val"],ROTATION),axis=2)
        weight = fit_gated_rotation(val,data["val"]["labels"])["rotate_shared"]
        reference = {"middle":pool(library,ROTATION), "deep":library["deep"]}
        descriptors = {s:{"middle":pool(b,("raw",))[:,0],"deep":b["deep"][:,0]}
                       for s,b in data.items()}
        scores = {}
        for variant in ("raw", "weighted"):
            spaces = {}
            for layer, vector in reference.items():
                x = choose(vector,variant,weight)
                a = standardized(x,x)[0][lesion]
                spaces[layer] = a, {s:standardized(x,d[layer])[1] for s,d in descriptors.items()}
            a,q = spaces["middle"]
            b,p = spaces["deep"]
            for depth, ratio in (("middle",1.),("blend",0.7)):
                context = None
                if ratio == 1.:
                    context = train_graph(a,48)
                else:
                    # Concatenation gives the same weighted two-layer cosine for the train graph.
                    c = np.column_stack((a*np.sqrt(ratio),b*np.sqrt(1-ratio)))
                    context = train_graph(c,48)
                regular = {s:ratio*(q[s]@a.T)+(1-ratio)*(p[s]@b.T) for s in data}
                scores[variant,depth,False] = regular
                graph = Graph("reciprocal",48,0.035,"fixed")
                scores[variant,depth,True] = {s:rerank(v,context,graph) for s,v in regular.items()}
        for name, recipe in cases():
            prior = {s:apply_subtype(v,calibration) if recipe.calibrated else v for s,v in raw.items()}
            sim = scores[recipe.reference,recipe.depth,recipe.reciprocal]
            votes = {s:votes_from_similarity(v,labels[lesion],recipe) for s,v in sim.items()}
            gate = Gate("overall",0.995,"fixed",recipe.neighbors)
            alpha = fit(prior["val"],votes["val"],data["val"]["labels"],gate)
            meta = dict(gallery_trust=alpha.tolist(), reference_weights=weight, train_sha256=library["sha256"],
                        subtype=calibration.tolist() if recipe.calibrated else None)
            for s,b in data.items():
                p = apply(prior[s],votes[s],alpha,gate)[0]
                result = save_case(args.output/name/f"seed{seed}"/s,b,p,recipe,meta,1.)
                rows.append(dict(recipe=name,seed=seed,split=s,**result))
        print("PASS one pass",seed,flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

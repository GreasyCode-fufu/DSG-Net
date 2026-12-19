"""Use a single right-angle view first and request another only on disagreement."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from dsg_round2_fusion import ROTATION, apply_subtype, ordered, save_case, write_ranking
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply, fit
from dsg_round2_views import SEEDS
from dsg_round3_orthogonal import fit_share, mix
from dsg_round4_paired_policy import TURNS, Neighbors, pool, read_inputs, rough_outputs


@dataclass(frozen=True)
class Cascade:
    start: str
    threshold: float
    routing: str
    confirmation: float
    feature_weight: float


def needs_second(base, first, recipe):
    agree = first.argmax(1) == base.argmax(1)
    certainty = (0.5 * (base + first)).max(1)
    if recipe.routing == "disagree":
        return ~agree
    if recipe.routing == "uncertain":
        return certainty < recipe.confirmation
    return ~agree | (certainty < recipe.confirmation)


def alternate(base, views, descriptors, recipe):
    order = TURNS.index(recipe.start)
    p, q = views[:, order], views[:, 1-order]
    f, g = descriptors[:, order], descriptors[:, 1-order]
    selected = base.max(1) < recipe.threshold
    another = selected & needs_second(base, p, recipe)
    value, feature = p.copy(), f.copy()
    value[another] = (p[another] + q[another]) * 0.5
    feature[another] = (f[another] + g[another]) * 0.5
    return value, feature, selected, another


def cases():
    for first in TURNS:
        for trigger in (0.94, 0.97, 0.985):
            for route, values in (("disagree", (0.,)), ("uncertain", (0.77,0.88)), ("either", (0.77,0.88))):
                for factor in (0.5,1.):
                    for minimum in values:
                        name = f"{first}_{trigger:g}_{route}_{minimum:g}_{factor:g}"
                        yield name, Cascade(first,trigger,route,minimum,factor)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {r["seed"]:r for r in json.loads(Path("docs/DSG_TUNING_SELECTION.json").read_text())["seeds"]}
    root = Path("runs/round2/multiview_embeddings")
    rows = []
    for seed in SEEDS:
        library, banks, updates = read_inputs(root, root, Path("runs/round3/orthogonal_cache"), seed)
        history = records[seed]
        weights = np.array(history["view_weights"])
        if library["metadata"]["checkpoint_sha256"] != history["checkpoint_sha256"]:
            raise ValueError("Control uses different checkpoint")
        stage_one = {s:rough_outputs(b, updates[s], weights) for s,b in banks.items()}
        stage_two = {s:(softmax(ordered(b,TURNS),axis=2), pool(b,TURNS)) for s,b in updates.items()}
        reference = np.einsum("nvc,v->nc", pool(library, ROTATION), weights)
        labels = library["labels"]
        lesion = labels < 2
        calibration = history["subtype_parameters"]
        for name,recipe in cases():
            addition = {s:alternate(v["p"],*stage_two[s],recipe) for s,v in stage_one.items()}
            alt_p, _, gate, _ = addition["val"]
            share = fit_share(stage_one["val"]["p"],alt_p,gate,banks["val"]["labels"],calibration,0.5)
            output, votes, calls = {}, {}, {}
            for s,state in stage_one.items():
                prob,desc,mask,second = addition[s]
                output[s] = apply_subtype(mix(state["p"],prob,mask,share),calibration)
                q = mix(state["descriptor"],desc,mask,recipe.feature_weight*share)
                a,b = standardized(reference,q)
                votes[s] = votes_from_similarity(b@a[lesion].T,labels[lesion],Neighbors())
                calls[s] = 1+(state["rotation_calls"]+(mask.sum()+second.sum())*bool(share))/len(q)
            memory = Gate("overall",0.995,"fixed")
            alpha = fit(output["val"],votes["val"],banks["val"]["labels"],memory)
            for s, b in banks.items():
                p = apply(output[s],votes[s],alpha,memory)[0]
                meta = dict(view_share=share, train_sha256=library["sha256"], memory_trust=alpha.tolist(),
                            extra_first=int(addition[s][2].sum()) if share else 0,
                            extra_second=int(addition[s][3].sum()) if share else 0)
                score = save_case(args.output/name/f"seed{seed}"/s,b,p,recipe,meta,calls[s])
                rows.append(dict(recipe=name,seed=seed,split=s,**score))
        print("PASS orientation cascade",seed,flush=True)
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

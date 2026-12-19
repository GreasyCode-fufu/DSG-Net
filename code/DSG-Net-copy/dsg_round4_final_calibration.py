"""Test bounded post-training calibration after the final one-pass DSG policy."""
import argparse
import json
from pathlib import Path

from dsg_round2_calibration import Calibration, read_probabilities, select_parameters, transform
from dsg_round2_fusion import read_bank, save_case, write_ranking
from dsg_round2_views import SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in SEEDS:
        source={s:read_bank(Path("runs/round2/original"),seed,s) for s in ("val","test")}
        previous={}
        for s,b in source.items():
            root=args.reference/f"seed{seed}"/s
            prior=json.loads((root/"provenance.json").read_text())
            if prior["seed"]!=seed or prior["split"]!=s:
                raise ValueError("The prior DSG evaluation does not match the calibration split")
            source[s]["metadata"] = prior
            previous[s]=read_probabilities(args.reference,seed,s,b)
        for shape in ("bias","affine"):
            for objective in ("natural","balanced","softf1"):
                for threshold in (.96,.985,1.01):
                    for penalty in (.06,.16):
                        label=f"{shape}_{objective}_gate{threshold:g}_penalty{penalty:g}"
                        recipe=Calibration(args.reference.name,shape,objective,threshold,penalty)
                        learned=select_parameters(previous["val"],source["val"]["labels"],recipe)
                        for s,b in source.items():
                            result=transform(previous[s],learned,recipe)
                            metrics=save_case(args.output/label/f"seed{seed}"/s,b,result,recipe,
                                dict(calibration=learned.tolist(),direct_parent=str(args.reference)),1.)
                            rows.append(dict(recipe=label,seed=seed,split=s,**metrics))
    write_ranking(args.output,rows)


if __name__=="__main__":
    main()

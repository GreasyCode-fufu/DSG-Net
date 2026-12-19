"""Replay a fitted fourth-round ConvNeXt or DSG policy directly from CLE images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax

import evaluate
from dsg_round2_fusion import read_bank, save_case
from dsg_round2_views import CLASSES, DATA, SEEDS
from dsg_round3_graph import Graph
from dsg_round3_orthogonal import Orientation
from dsg_round4_paired_policy import TURNS, Policy
from run_dsg_round3_reciprocal import build_gallery, load_checkpoint, predict


def read_images(batch, fn):
    for item in batch:
        with Image.open(item) as image:
            yield fn(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("train_bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    graph = Graph("cosine",48,0.,"fixed")
    for seed in SEEDS:
        raw = json.loads((args.policy / f"seed{seed}" / "val" / "provenance.json").read_text())
        recipe, fitted = Policy(**raw["fusion"]), raw["parameters"]
        path, digest = Path(raw["checkpoint"]), raw["checkpoint_sha256"]
        model, norm, source = load_checkpoint(path, digest, raw["model"], device)
        transform = evaluate.build_transform(raw.get("size",224), *norm)
        if recipe.use_rotation:
            history = dict(view_weights=fitted["view_weights"],
                           subtype_parameters=fitted["validation_calibration"])
            train = read_bank(args.train_bank,seed,"train")
            if (train["metadata"]["checkpoint_sha256"] != digest
                    or train["sha256"] != fitted["train_gallery_sha256"]):
                raise ValueError("Learned policy and gallery reference mismatch")
            gallery, graph_context = build_gallery(train, history, graph)
            angle = Orientation(TURNS,"supplement","both","cosine",0.97) if recipe.use_turns else None
            memory = fitted["gallery_trust"] if recipe.use_gallery else (0.,0.)
        for split in ("val","test"):
            paths, labels = evaluate.load_test_data(DATA / split,CLASSES)
            rows, more = [], 0
            with torch.inference_mode():
                for start in range(0,len(paths),64):
                    stack = torch.stack(list(read_images(paths[start:start+64],transform))).to(device)
                    if recipe.use_rotation:
                        probability, additions, _ = predict(model,None,stack,gallery,graph_context,history,
                            graph,memory,None,np.zeros(2),angle,fitted["turn_share"])
                        more += additions
                    else:
                        probability = softmax(model(stack).float().cpu().numpy().astype(np.float64),axis=1)
                    rows.append(probability)
            data = dict(paths=paths,labels=labels,sha256=None,metadata=dict(
                seed=seed,split=split,checkpoint=str(path),checkpoint_sha256=digest,model=raw["model"],
                norm_source=source))
            values = save_case(args.output/f"seed{seed}"/split,data,np.concatenate(rows),recipe,fitted,
                               1+more/len(paths))
            print("PASS direct",seed,split,values["macro_f1"],values["auc_roc_macro"],flush=True)


if __name__ == "__main__":
    main()

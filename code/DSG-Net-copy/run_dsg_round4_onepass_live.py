"""Replay a chosen single-forward DSG memory policy directly on images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

import evaluate
from dsg_round2_calibration import Calibration, transform as calibrate
from dsg_round2_fusion import ROTATION, apply_subtype, read_bank, save_case
from dsg_round2_local_memory import votes_from_similarity
from dsg_round2_memory import standardized
from dsg_round2_memory_gate import Gate, apply
from dsg_round2_views import CLASSES, DATA, SEEDS
from dsg_round3_coarse import Coarse, correct, evidence
from dsg_round4_normal_evidence import NormalReadout
from dsg_round4_trust_limits import TrustLimit
from dsg_round3_graph import Graph, rerank, train_graph
from dsg_round4_extended_gallery import ExtendedGallery, neighborhood, vote
from dsg_round4_onepass_memory import OnePass, choose
from dsg_round4_paired_policy import pool
from run_dsg_round2_local import raw_and_feature
from run_dsg_round3_reciprocal import load_checkpoint
from run_dsg_round4_live import read_images


@torch.inference_mode()
def read_logits(model, images, deep):
    values = []
    hook = model.head.register_forward_pre_hook(lambda _m, inputs: values.append(inputs[0])) if deep else None
    try:
        logits, early = raw_and_feature(model, images, "mean")
    finally:
        if hook is not None:
            hook.remove()
    return logits.float().cpu().numpy(), early.cpu().numpy(), values[0].float().cpu().numpy() if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selected_case", type=Path)
    parser.add_argument("gallery_banks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--normal-case", type=Path)
    parser.add_argument("--calibration-case", type=Path)
    parser.add_argument("--alternative-gallery", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    for seed in SEEDS:
        folder = args.selected_case / f"seed{seed}" / "val"
        meta = json.loads((folder / "provenance.json").read_text())
        configured = meta["fusion"]
        extended = "maximum" in configured
        revised_trust = TrustLimit(**configured) if "bound" in configured else None
        if extended:
            policy = ExtendedGallery(**configured)
        elif revised_trust is not None:
            policy = ExtendedGallery(revised_trust.neighbors,0.,0.5)
            extended = True
        else:
            policy = OnePass(**configured)
        fitted = meta["parameters"]
        digest = meta["checkpoint_sha256"]
        for root in (args.gallery_banks,*args.alternative_gallery):
            train = read_bank(root,seed,"train")
            if (train["sha256"],train["metadata"]["checkpoint_sha256"]) == (fitted["train_sha256"],digest):
                break
        else:
            raise ValueError("Expected the candidate-specific training feature bank")
        path = Path(meta["checkpoint"])
        model,norm,source = load_checkpoint(path,digest,meta["model"],device)
        transform = evaluate.build_transform(meta["size"], *norm)
        labels = train["labels"]
        keep = labels < 2
        weights = np.asarray(fitted.get("reference_weights",[1.,0.,0.,0.]))
        variant = "raw" if extended else policy.reference
        depth = "middle" if extended else policy.depth
        use_graph = False if extended else policy.reciprocal
        neighbors = policy.maximum if extended else policy.neighbors
        layers = [(choose(pool(train,ROTATION),variant,weights), 1.)]
        if depth == "blend":
            middle = layers[0][0]
            layers = [(middle,0.7),(choose(train["deep"],variant,weights),0.3)]
        reference = [standardized(x,x)[0][keep] for x,_ in layers]
        extra_spec = extra_parameters = normal_layers = None
        if args.normal_case is not None:
            f = args.normal_case / f"seed{seed}" / "val" / "provenance.json"
            saved = json.loads(f.read_text())
            extra_spec, extra_parameters = NormalReadout(**saved["fusion"]), saved["parameters"]
            if (extra_parameters["train_sha256"] != train["sha256"]
                    or saved["checkpoint_sha256"] != digest
                    or Path(extra_parameters["baseline"]).name != args.selected_case.name):
                raise ValueError("Normal correction was fitted with a different gallery or subtype policy")
            normal_layers = dict(middle=pool(train,("raw",))[:,0], deep=train["deep"][:,0])
        calibration_spec = calibration_parameters = None
        if args.calibration_case is not None:
            f = args.calibration_case / f"seed{seed}" / "val" / "provenance.json"
            record = json.loads(f.read_text())
            if record["checkpoint_sha256"] != digest or record["seed"] != seed or record["split"] != "val":
                raise ValueError("Final affine parameters came from different model weights or seed")
            calibration_spec = Calibration(**record["fusion"])
            calibration_parameters = record["parameters"]["calibration"]
        context = None
        graph = Graph("reciprocal",48,0.035,"fixed")
        if use_graph:
            joined = np.column_stack([t * np.sqrt(w) for t,(_,w) in zip(reference,layers,strict=True)])
            context = train_graph(joined,graph.graph_k)
        for split in ("val","test"):
            paths, truth = evaluate.load_test_data(DATA/split,CLASSES)
            outputs = []
            for start in range(0,len(paths),64):
                images = torch.stack(list(read_images(paths[start:start+64],transform))).to(device)
                need_deep = len(layers) == 2 or (extra_spec is not None and extra_spec.features != "middle")
                logits,middle,deep = read_logits(model,images,need_deep)
                p = softmax(logits.astype(np.float64),axis=1)
                if not extended and policy.calibrated:
                    p = apply_subtype(p,fitted["subtype"])
                score = sum(w*(standardized(x,z)[1]@r.T)
                            for (x,w),z,r in zip(layers,(middle,deep)[:len(layers)],reference,strict=True))
                if use_graph:
                    score = rerank(score,context,graph)
                if extended:
                    votes = vote(*neighborhood(score,neighbors),labels[keep],policy)
                else:
                    votes = votes_from_similarity(score,labels[keep],policy)
                threshold = revised_trust.threshold if revised_trust else 0.995
                result,_ = apply(p,votes,fitted["gallery_trust"],Gate("overall",threshold,"fixed",neighbors))
                if extra_spec is not None:
                    selected_layers = ("middle","deep") if extra_spec.features == "joint" else (extra_spec.features,)
                    vectors = {"middle":middle, "deep":deep}
                    normalized = [standardized(normal_layers[name],vectors[name]) for name in selected_layers]
                    norm_train, norm_query = map(np.column_stack, zip(*normalized, strict=True))
                    if len(selected_layers) == 2:
                        norm_train, norm_query = norm_train / np.sqrt(2.), norm_query / np.sqrt(2.)
                    if extra_spec.method == "linear":
                        trained = extra_parameters["fitted_classifier"]
                        local = norm_query @ np.asarray(trained["coefficients"]) + trained["intercept"][0]
                    else:
                        coarse = Coarse("raw",extra_spec.method,int(extra_spec.size),0.)
                        local = evidence(norm_query @ norm_train.T,labels,coarse)
                    result,_ = correct(result,local,extra_parameters["weight"],extra_spec.margin)
                if calibration_spec is not None:
                    result = calibrate(result,calibration_parameters,calibration_spec)
                outputs.append(result)
            bank = dict(paths=paths, labels=truth, sha256=None, metadata=dict(seed=seed,split=split,
                        checkpoint=str(path),checkpoint_sha256=digest,model=meta["model"],norm_source=source))
            saved = save_case(args.output/f"seed{seed}"/split,bank,np.concatenate(outputs),calibration_spec or extra_spec or revised_trust or policy,
                              {**fitted,"normal_case":extra_parameters,"affine":calibration_parameters},1.)
            print("PASS live one pass",seed,split,saved["macro_f1"],saved["auc_roc_macro"],flush=True)


if __name__ == "__main__":
    main()

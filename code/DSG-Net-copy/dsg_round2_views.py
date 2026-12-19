"""Cache deterministic, label-independent views for DSG-Net fusion experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

import evaluate
from consensus_manifest import sha256_file
from models.dsg_tuning import RECIPES, build
from models.dsg_warm import WARM, build_warm
from run_dsg_trial import CLASSES, DATA, ROOT

SEEDS = (42, 43, 44)
STATIC_VIEWS = (
    "raw", "rot_m10", "rot_p10", "flip_h", "flip_v", "flip_hv",
    "rot_m5", "rot_p5", "rot_m15", "rot_p15",
    "zoom_in", "zoom_out", "contrast_low", "contrast_high", "edge_light",
)
DIRECTION_VIEWS = ("axis_align", "bank_align", "axis_flip", "axis_offset")
PHOTOMETRIC_VIEWS = ("shade", "local_contrast", "gamma_low", "gamma_high", "soft_denoise")
ORTHOGONAL_VIEWS = ("quarter_turn", "three_quarter_turn", "main_diagonal", "anti_diagonal")
VIEWS = (*STATIC_VIEWS, *DIRECTION_VIEWS, *PHOTOMETRIC_VIEWS, *ORTHOGONAL_VIEWS)
EXPECTED_SIZE = {"train": 2077, "val": 427, "test": 576}


def direction_aligned(x, name):
    gray = x.mean(1, keepdim=True)
    gx = gray[...,1:-1,2:] - gray[...,1:-1,:-2]
    gy = gray[...,2:,1:-1] - gray[...,:-2,1:-1]
    strength = gx.square() + gy.square() + 1e-6
    centered = torch.linspace(-1,1,strength.shape[-1],device=x.device,dtype=x.dtype)
    taper = (1 - 0.45 * centered.square())
    spatial = taper[None,:] * taper[:,None]
    diagonal = ((gx.square()-gy.square()) / strength.sqrt() * spatial).mean((1,2,3))
    cross = (2 * gx * gy / strength.sqrt() * spatial).mean((1,2,3))
    stability = (diagonal.square() + cross.square()).sqrt() / strength.sqrt().mean((1,2,3))
    orientation = 0.5 * torch.atan2(cross,diagonal)
    step = np.pi/4 if name=="bank_align" else np.pi/2
    residual = ((orientation/step).round()*step-orientation).clamp(-np.pi/12,np.pi/12)
    residual = torch.where(stability>0.08,residual,residual.new_zeros(()))
    if name=="axis_offset":
        residual = (residual+np.pi/24).clamp(-np.pi/12,np.pi/12)
    c,s = residual.cos(),residual.sin()
    zero = torch.zeros_like(c)
    transform = torch.stack((c,s,zero,-s,c,zero),dim=1).reshape(-1,2,3)
    grid=F.affine_grid(transform,x.shape,align_corners=False)
    shifted=F.grid_sample(x,grid,mode="bilinear",padding_mode="reflection",align_corners=False)
    return shifted.flip((-1,)) if name=="axis_flip" else shifted


def photometric(x, name):
    if name in ("gamma_low", "gamma_high"):
        mean=x.new_tensor((0.485,0.456,0.406))[None,:,None,None]
        scale=x.new_tensor((0.229,0.224,0.225))[None,:,None,None]
        intensity=(x*scale+mean).clamp(0,1)
        mapped=intensity.pow(0.85 if name=="gamma_low" else 1.18)
        return (mapped-mean)/scale
    if name in ("shade", "local_contrast"):
        width=31
        center=F.avg_pool2d(x,width,1,width//2,count_include_pad=False)
        if name=="shade":
            return x-0.35*(center-x.mean((-2,-1),keepdim=True))
        moment=F.avg_pool2d(x.square(),width,1,width//2,count_include_pad=False)
        scale=(moment-center.square()).clamp_min(0.04).sqrt()
        return x+0.18*((x-center)/scale).clamp(-2.5,2.5)
    smooth=F.avg_pool2d(x,3,1,1,count_include_pad=False)
    residual=x-smooth
    return x-0.30*residual*torch.exp(-residual.abs()/0.35)


def view_tensor(x, name):
    """Transform a batch after the archived resize, center crop and normalization."""
    if name == "raw":
        return x
    if name in PHOTOMETRIC_VIEWS:
        return photometric(x,name)
    if name in DIRECTION_VIEWS:
        return direction_aligned(x,name)
    if name in ORTHOGONAL_VIEWS:
        if name == "quarter_turn":
            return torch.rot90(x, 1, (-2, -1))
        if name == "three_quarter_turn":
            return torch.rot90(x, 3, (-2, -1))
        diagonal = x.transpose(-2, -1)
        return diagonal if name == "main_diagonal" else diagonal.flip((-2, -1))
    if name.startswith("flip_"):
        dims = {"flip_h": (-1,), "flip_v": (-2,), "flip_hv": (-1, -2)}[name]
        return x.flip(dims)
    if name.startswith("rot_"):
        angle = int(name[5:]) * (-1 if name[4] == "m" else 1)
        base_pad = 32 if abs(angle) > 10 else 24
        pad = (base_pad * max(x.shape[-2:]) + 223) // 224
        expanded = F.pad(x, (pad,) * 4, mode="reflect")
        turned = rotate(expanded, angle, interpolation=InterpolationMode.BILINEAR)
        return turned[..., pad:pad+x.shape[-2], pad:pad+x.shape[-1]]
    if name in ("zoom_in", "zoom_out"):
        border = 7
        resized = x[..., border:-border, border:-border] if name == "zoom_in" else F.pad(
            x, (border,) * 4, mode="reflect"
        )
        return F.interpolate(resized, x.shape[-2:], mode="bilinear", align_corners=False, antialias=True)
    if name in ("contrast_low", "contrast_high"):
        center = x.mean((-2, -1), keepdim=True)
        gain = 0.85 if name == "contrast_low" else 1.15
        return center + (x - center) * gain
    if name == "edge_light":
        blurred = F.avg_pool2d(F.pad(x, (1,) * 4, mode="reflect"), 3, stride=1)
        return x + 0.25 * (x - blurred)
    raise ValueError(f"Unknown view {name}")


@torch.inference_mode()
def predict_views(model, paths, transform, view_names, batch_size, device,
                  features=False, tiles=False, stage2=False, covariance=False, patch_grid=2, feature_module=None):
    logits, deep, middle, grids, shallow, covariance_rows, correlation_rows = [], [], [], [], [], [], []
    if covariance:
        rng=torch.Generator().manual_seed(541)
        basis=F.normalize(torch.randn((384,24),generator=rng),dim=0).to(device)
        diagonal=torch.triu_indices(24,24,device=device)

    hooks = []
    if features:
        if view_names[0] != "raw":
            raise ValueError("Feature extraction must begin with the raw input")
        def capture_middle(_model, _inputs, output):
            output = output.float()
            middle.append(torch.cat((output.mean((-2,-1)),output.std((-2,-1),correction=0)),1).cpu().numpy())
            if tiles:
                grids.append(F.adaptive_avg_pool2d(output, (patch_grid, patch_grid)).flatten(2).transpose(1,2).cpu().numpy())
            if covariance:
                projection=output.flatten(2).transpose(1,2)@basis
                projection=projection-projection.mean(1,keepdim=True)
                matrix=projection.transpose(1,2)@projection/projection.shape[1]
                std=matrix.diagonal(dim1=1,dim2=2).clamp_min(1e-5).sqrt()
                correlation=matrix/(std[:,:,None]*std[:,None,:])
                covariance_rows.append(matrix[:,diagonal[0],diagonal[1]].cpu().numpy())
                correlation_rows.append(correlation[:,diagonal[0],diagonal[1]].cpu().numpy())

        hooks = [
            model.head.register_forward_pre_hook(lambda _model, inputs: deep.append(inputs[0].float().cpu().numpy())),
            (model.oca2 if feature_module is None else feature_module).register_forward_hook(capture_middle),
        ]
        if stage2:
            def capture_shallow(_model,_inputs,output):
                x=output.float()
                shallow.append(torch.cat((x.mean((-2,-1)),x.std((-2,-1),correction=0)),1).cpu().numpy())

            hooks.append(model.oca1.register_forward_hook(capture_shallow))
    try:
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start+batch_size]:
                with Image.open(path) as image:
                    images.append(transform(image.convert("RGB")))
            batch = torch.stack(images).to(device)
            logits.append(torch.stack([model(view_tensor(batch, view)).float() for view in view_names], 1)
                          .cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()
    result = {"logits": np.concatenate(logits, axis=0)}
    if features:
        view_count = len(view_names)

        def consolidate(maps):
            if view_count == 1:
                return np.concatenate(maps)
            return np.concatenate([np.stack(maps[i:i+view_count],axis=1)
                                   for i in range(0,len(maps),view_count)])

        result.update(deep=consolidate(deep), middle=consolidate(middle))
        if tiles:
            result["tiles"] = consolidate(grids)
        if stage2:
            result["shallow"] = consolidate(shallow)
        if covariance:
            result["covariance"] = consolidate(covariance_rows)
            result["correlation"] = consolidate(correlation_rows)
    return result


def preprocessor(size, mean, std, interpolation):
    if interpolation == "bilinear":
        return evaluate.build_transform(size, mean, std)
    mode = InterpolationMode[interpolation.upper()]
    return transforms.Compose((
        transforms.Resize(int(size*1.143), interpolation=mode),
        transforms.CenterCrop(size),transforms.ToTensor(),transforms.Normalize(mean,std)
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=(*RECIPES, *WARM), default="baseline")
    parser.add_argument("--weights-template", help="Checkpoint path containing {seed}")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--splits", nargs="+", choices=tuple(EXPECTED_SIZE), default=("val", "test"))
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=STATIC_VIEWS)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument("--patch-grid", type=int, choices=(2, 4), default=2,
                        help="Spatial grid used when saving OCA tiles")
    parser.add_argument("--stage2", action="store_true")
    parser.add_argument("--covariance", action="store_true")
    parser.add_argument("--size", type=int, choices=(224, 256, 288, 320, 336, 384), default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--interpolation", choices=("bilinear","bicubic","lanczos"), default="bilinear")
    args = parser.parse_args()
    if (args.tiles or args.stage2 or args.covariance) and not args.features:
        parser.error("Optional feature summaries require --features")
    if args.patch_grid != 2 and not args.tiles:
        parser.error("Changing the patch grid requires --tiles")
    args.output.mkdir(parents=True, exist_ok=False)
    records = json.loads((ROOT / "docs/SELECTED_MODEL.json").read_text())["trials"]
    device = torch.device("cuda")
    for record in records:
        seed = record["seed"]
        if seed not in args.seeds:
            continue
        weights = Path(args.weights_template.format(seed=seed) if args.weights_template else record["weights"])
        digest = sha256_file(weights)
        if args.weights_template is None and digest != record["checkpoint_sha256"]:
            raise ValueError(f"Unexpected reference checkpoint for seed {seed}")
        model = build_warm(args.model) if args.model in WARM else build(RECIPES[args.model])
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        model = model.to(device).eval()
        info = argparse.Namespace(weights=str(weights), norm_mean=None, norm_std=None, run_meta=None)
        mean, std, source = evaluate.resolve_norm(info)
        transform = preprocessor(args.size, mean, std, args.interpolation)
        for split in args.splits:
            paths, labels = evaluate.load_test_data(DATA / split, CLASSES)
            if len(paths) != EXPECTED_SIZE[split] or len(set(paths)) != len(paths):
                raise ValueError(f"Unexpected {split} split")
            predictions = predict_views(model, paths, transform, args.views, args.batch_size, device, args.features, args.tiles, args.stage2, args.covariance, args.patch_grid,
                                        feature_module=model.stages[2] if args.model == "r4_plain" else None)
            metadata = json.dumps(dict(checkpoint=str(weights.resolve()), checkpoint_sha256=digest,
                                       seed=seed, split=split, model=args.model, norm_source=source, size=args.size, interpolation=args.interpolation))
            if args.patch_grid != 2:
                metadata = json.dumps({**json.loads(metadata), "patch_grid": args.patch_grid})
            filename = args.output / f"seed{seed}_{split}.npz"
            np.savez_compressed(filename, paths=paths, labels=labels, views=args.views,
                                metadata=metadata, **predictions)
            print(filename, predictions["logits"].shape, flush=True)


if __name__ == "__main__":
    main()

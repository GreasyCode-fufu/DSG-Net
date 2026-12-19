"""Warm-start DSG-Net module ablations with a matched control."""
import math

import torch
from torch.nn import functional as F

from models.Convnext import convnext_tiny
from models.dsg_round4 import R4_ARCHIVE, R4_DISTILL, R4_EQUIV, R4_MODULES, R4_RESTART, attach_round4
from models.dsg_round2 import FROM_IMAGENET, ROUND2, attach_round2
from models.dsg_round3_style import STYLE, attach_style
from models.dsg_round3_mil import MIL, attach_mil
from models.dsg_round3 import HIERARCHY, ORIENTATION, SMALL, attach_hierarchy, attach_orientation
from models.dsg_tuning import Recipe, build, tensor_direction_weight, tensor_oca
from models.optimize.convnext_cle_dsg import (DSGConvNeXt, _diffs, _orientation_energy,
    convnext_tiny_cle_dose_late, convnext_tiny_cle_oca)

FULL = ("full_control", "full_joint")
LESION = ("lesion_head", "lesion_multiscale")
LOCAL = ("local_control", "local_dose")
ADAPT = ("adapt_control", "adapt_consistency", "adapt_rotation_distill", "adapt_pair", "adapt_sqrt_prior")
SELECT = ("select_control", "select_dose", "select_joint", "select_oca_pyramid")
WARM = ("warm_control", "warm_oca", "warm_dose", "warm_joint", *FULL, *LESION, *SELECT, *ADAPT, *LOCAL, *ROUND2, *FROM_IMAGENET, *ORIENTATION, *HIERARCHY, *SMALL, *MIL, *STYLE, *R4_RESTART, *R4_ARCHIVE, *R4_DISTILL, *R4_EQUIV)


def oca_entropy(layer, x):
    with torch.amp.autocast(x.device.type, enabled=False):
        gx, gy = _diffs(x.float())
        directions = gx, gy, (gx + gy) / math.sqrt(2), (gx - gy) / math.sqrt(2)
        k = layer.window
        e = torch.stack([F.avg_pool2d(g.abs(), k, 1, k // 2, count_include_pad=False)
                         for g in directions], dim=1)
        dist = (e + 1e-6) / (e.sum(1, keepdim=True) + 4e-6)
        concentration = 1 + (dist * dist.log()).sum(1) / math.log(4)
        standardized = (concentration - concentration.mean((2, 3), keepdim=True)) / (
            concentration.std((2, 3), keepdim=True) + 1e-5
        )
        w = torch.sigmoid(standardized)
    return x + layer.scale[None, :, None, None] * x * w.to(x.dtype)


def true_diagonal(layer, y, equalize=False):
    e = _orientation_energy(y.float())
    if equalize:
        e = e / e.new_tensor([1, 1, math.sqrt(2), math.sqrt(2)])[None, :, None]
    gate = (e / e.sum(1, keepdim=True).clamp_min(1e-6)).to(y.dtype)
    hh, vv = layer.h(y), layer.v(y)
    vector = (layer.h.weight.squeeze(2) + layer.v.weight.squeeze(3)) * 0.5
    diagonal = torch.diag_embed(vector)
    k = vector.shape[-1]
    d1 = F.conv2d(y, diagonal, padding=k // 2, groups=y.shape[1])
    d2 = F.conv2d(y, diagonal.flip(-1), padding=k // 2, groups=y.shape[1])
    terms = (hh, vv, d1, d2)
    if equalize:
        def rms(tensor):
            return tensor.detach().float().square().mean((-2, -1), keepdim=True).add(1e-5).sqrt()
        amplitude = rms(y)
        terms = tuple(term * (amplitude / rms(term)).clamp(max=8).to(y.dtype) for term in terms)
    response = sum(gate[:, i, :, None, None] * term for i, term in enumerate(terms))
    return y + layer.scale[None, :, None, None] * response


def build_warm(name, num_classes=3):
    if name == "r4_plain":
        return convnext_tiny(num_classes=num_classes)
    if name == "r4_historical_oca":
        return convnext_tiny_cle_oca(num_classes)
    if name == "r4_historical_dose":
        return convnext_tiny_cle_dose_late(num_classes)
    if name in SMALL:
        small = DSGConvNeXt(num_classes, dose="late", dose_k=15, ptg=(), oca=(1, 2),
                            depths=(3, 3, 27, 3))
        return attach_orientation(small, name)
    model = build(Recipe(), num_classes)
    if name in (*R4_MODULES, "r4_dihedral_joint", "r4_prior_joint", "r4_distill_joint", "r4_equiv_joint"):
        return attach_round4(model, name)
    if name in ("warm_oca", "warm_joint", "full_joint"):
        for stage in (1, 2):
            layer = getattr(model, f"oca{stage}")
            layer.forward = lambda x, current=layer: oca_entropy(current, x)
    if name in ("warm_dose", "warm_joint", "full_joint"):
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                layer = block.dose
                layer.forward = lambda x, current=layer: true_diagonal(current, x)
    if name in ("select_dose", "select_joint"):
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                layer = block.dose
                layer.forward = lambda x, current=layer: true_diagonal(current, x, equalize=True)
    if name == "select_joint":
        for stage in (1, 2):
            layer = getattr(model, f"oca{stage}")
            layer.forward = lambda x, current=layer: tensor_oca(current, x, 5)
    if name == "local_dose":
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                layer = block.dose
                layer.forward = lambda x, current=layer: local_dose(current, x)
    if name == "select_oca_pyramid":
        for stage in (1, 2):
            layer = getattr(model, f"oca{stage}")
            layer.pyramid_scale = torch.nn.Parameter(torch.zeros_like(layer.scale))
            original = layer.forward
            layer.forward = lambda x, current=layer, reference=original: \
                oca_pyramid(current, reference, x)
    if name in LESION:
        attach_lesion_head(model, name == "lesion_multiscale")
    if name in STYLE:
        return attach_style(model, name)
    if name in MIL:
        return attach_mil(model, name)
    if name in HIERARCHY:
        return attach_hierarchy(model, name)
    if name in ORIENTATION:
        return attach_orientation(model, name)
    return attach_round2(model, name) if name in (*ROUND2, *FROM_IMAGENET) else model



def oca_pyramid(layer, original, x):
    with torch.amp.autocast(x.device.type, enabled=False):
        gx, gy = _diffs(x.float())
        moments = gx.square(), gy.square(), gx * gy
        fine = tensor_direction_weight(moments, 3)
        coarse = tensor_direction_weight(moments, 7)
    return original(x) + x * layer.pyramid_scale[None, :, None, None] * (fine - coarse).to(x.dtype)


def attach_lesion_head(model, use_middle):
    width = model.head.in_features
    mid_width = 384
    model.subtype = torch.nn.Linear(width + (mid_width if use_middle else 0), 1)
    torch.nn.init.zeros_(model.subtype.weight)
    torch.nn.init.zeros_(model.subtype.bias)

    def forward(x):
        middle = None
        for index in range(4):
            x = model.stages[index](model.downsample_layers[index](x))
            if index in model.oca_ids:
                x = getattr(model, f"oca{index}")(x)
            if use_middle and index == 2:
                middle = F.layer_norm(x.mean((-2, -1)).float(), (mid_width,))
        feature = model.norm(x.mean((-2, -1)))
        logits = model.head(feature).float()
        fused = torch.cat((feature, middle), dim=1) if use_middle else feature
        adjustment = 0.5 * model.subtype(fused).float().flatten().tanh()
        lesion = torch.logsumexp(logits[:, :2], 1) - logits[:, 2]
        subtype = logits[:, 1] - logits[:, 0] + adjustment
        mass = F.logsigmoid(lesion)
        return torch.stack((mass + F.logsigmoid(-subtype), mass + F.logsigmoid(subtype),
                            F.logsigmoid(-lesion)), dim=1)

    model.forward = forward



def local_dose(layer, y):
    with torch.amp.autocast(y.device.type, enabled=False):
        gx, gy = _diffs(y.float())
        features = (gx.abs(), gy.abs(), (gx + gy).abs(), (gx - gy).abs())
        local = torch.stack([F.avg_pool2d(v, 5, 1, 2, count_include_pad=False)
                             for v in features], dim=1)
        local_gate = local / local.sum(1, keepdim=True).clamp_min(1e-6)
        energy = torch.stack([v.mean((-2, -1)) for v in features], dim=1)
        global_gate = energy / energy.sum(1, keepdim=True).clamp_min(1e-6)
        gate = (0.5 * local_gate + 0.5 * global_gate[..., None, None]).to(y.dtype)
    horizontal, vertical = layer.h(y), layer.v(y)
    branches = (horizontal, vertical, layer.h(vertical), layer.v(horizontal))
    response = sum(gate[:, index] * branch for index, branch in enumerate(branches))
    return y + layer.scale[None, :, None, None] * response

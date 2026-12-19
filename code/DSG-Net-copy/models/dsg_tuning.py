"""Controlled, checkpoint-compatible DSG-Net variants."""
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from models.optimize.convnext_cle_dsg import _diffs, convnext_tiny_cle_oca_strip


@dataclass(frozen=True)
class Recipe:
    normalized_oca: bool = False
    reflect_dose: bool = False
    oca_gain: float = 1.0
    dose_gain: float = 1.0
    bicubic: bool = False
    flips: bool = False
    cam: float = 0.0
    short_side: int = 256
    resize_square: bool = False
    anchor: float = 0.5
    gated: bool = False
    gate_confidence: float = 0.99
    class_gate: bool = False
    bias_source: str = ""
    balanced: bool = False
    tensor_window: int = 0
    view_fit: str = ""
    view_kind: str = "flip"
    rotation_degrees: int = 10
    interpolation: str = ""
    subtype_calibration: bool = False
    vector_calibration: bool = False
    bias_batch: str = "probes"
    dual: bool = False
    fusion: str = "mean"
    cascade: bool = False


RECIPES = {
    "baseline": Recipe(),
    "oca_unit_diagonal": Recipe(normalized_oca=True),
    "dose_reflect": Recipe(reflect_dose=True),
    "joint_direction": Recipe(normalized_oca=True, reflect_dose=True),
    "oca_down": Recipe(oca_gain=0.75),
    "dose_up": Recipe(dose_gain=1.25),
    "dose_down": Recipe(dose_gain=0.75),
    "bicubic_single": Recipe(bicubic=True),
    "aspect_bilinear": Recipe(interpolation="BILINEAR"),
    "aspect_bilinear_rotate": Recipe(interpolation="BILINEAR", flips=True, gated=True,
                                     view_kind="rotate_flip"),
    "square_bilinear": Recipe(resize_square=True, interpolation="BILINEAR"),
    "square_bilinear_rotate": Recipe(resize_square=True, interpolation="BILINEAR", flips=True,
                                     gated=True, view_kind="rotate_flip"),
    "square_bicubic": Recipe(bicubic=True, resize_square=True),
    "square_bicubic_rotate": Recipe(bicubic=True, resize_square=True, flips=True,
                                     gated=True, view_kind="rotate_flip"),
    "bilinear_flip": Recipe(flips=True),
    "bicubic_flip": Recipe(bicubic=True, flips=True),
    "oca_strong": Recipe(oca_gain=4.0),
    "dose_strong": Recipe(dose_gain=6.0),
    "both_strong": Recipe(oca_gain=4.0, dose_gain=6.0),
    "soft_cam25": Recipe(cam=0.25),
    "soft_cam50": Recipe(cam=0.50),
    "soft_cam25_flip": Recipe(cam=0.25, flips=True),
    "narrow272": Recipe(short_side=272),
    "wide240": Recipe(short_side=240),
    "flip_uniform": Recipe(flips=True, anchor=0.25),
    "cascade_flip": Recipe(flips=True, cascade=True),
    "cascade_rotate": Recipe(flips=True, cascade=True, view_kind="rotate"),
    "rotate_learned_cascade": Recipe(flips=True, cascade=True, view_kind="rotate", view_fit="rotate_shared"),
    "rotate_learned_cascade_subtype": Recipe(flips=True, cascade=True, view_kind="rotate",
                                             view_fit="rotate_shared", bias_source="rotate_learned_cascade",
                                             bias_batch="learned_cascade", subtype_calibration=True),
    "cascade_rotate_bias": Recipe(flips=True, cascade=True, view_kind="rotate",
                                  bias_source="cascade_rotate", bias_batch="cascade"),
    "cascade_rotate_subtype": Recipe(flips=True, cascade=True, view_kind="rotate",
                                     bias_source="cascade_rotate", bias_batch="cascade",
                                     subtype_calibration=True),
    "flip_heavy_anchor": Recipe(flips=True, anchor=0.67),
    "flip_gate99": Recipe(flips=True, gated=True),
    "calibrated_single": Recipe(bias_source="baseline"),
    "calibrated_single_balanced": Recipe(bias_source="baseline", balanced=True),
    "calibrated_flip": Recipe(flips=True, bias_source="bilinear_flip"),
    "calibrated_flip_balanced": Recipe(flips=True, bias_source="bilinear_flip", balanced=True),
    "tensor_oca3": Recipe(tensor_window=3, oca_gain=4),
    "tensor_oca5": Recipe(tensor_window=5, oca_gain=4),
    "tensor_oca3_flip": Recipe(tensor_window=3, oca_gain=4, flips=True),
    "fitted_flip_weak": Recipe(flips=True, view_fit="weak"),
    "fitted_flip_strong": Recipe(flips=True, view_fit="strong"),
    "fitted_flip_gate": Recipe(flips=True, view_fit="weak", gated=True),
    "rotate_gated": Recipe(flips=True, gated=True, view_kind="rotate"),
    "rotate_mix": Recipe(flips=True, gated=True, view_kind="rotate_flip"),
    "rotate_stable_soft": Recipe(flips=True, gated=True, view_kind="rotate_flip", view_fit="stable_soft"),
    "rotate_stable_symmetric": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                                      view_fit="stable_symmetric"),
    "rotate_fit_shared": Recipe(flips=True, gated=True, view_kind="rotate_flip", view_fit="rotate_shared"),
    "rotate_fit_class": Recipe(flips=True, gated=True, view_kind="rotate_flip", view_fit="rotate_class"),
    "rotate_fit_class_subtype": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                                       view_fit="rotate_class", bias_source="rotate_fit_class",
                                       bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_angle5": Recipe(flips=True, gated=True, view_kind="rotate_flip", rotation_degrees=5,
                                view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_angle15": Recipe(flips=True, gated=True, view_kind="rotate_flip", rotation_degrees=15,
                                 view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                 bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_gate98": Recipe(flips=True, gated=True, view_kind="rotate_flip", gate_confidence=0.98,
                                view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_class_gate": Recipe(flips=True, gated=True, view_kind="rotate_flip", gate_confidence=0.995,
                                    class_gate=True, view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                    bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_gate995": Recipe(flips=True, gated=True, view_kind="rotate_flip", gate_confidence=0.995,
                                 view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                 bias_batch="rotation_fit", subtype_calibration=True),
    "rotate_fit_shared_subtype": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                                        view_fit="rotate_shared", bias_source="rotate_fit_shared",
                                        bias_batch="rotation_fit", subtype_calibration=True),
    "shift_gated": Recipe(flips=True, gated=True, view_kind="shift"),
    "lanczos_single": Recipe(interpolation="LANCZOS"),
    "lanczos_flip": Recipe(interpolation="LANCZOS", flips=True),
    "hamming_flip": Recipe(interpolation="HAMMING", flips=True),
    "class_scale_flip": Recipe(flips=True, bias_source="bilinear_flip", vector_calibration=True),
    "class_scale_rotate": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                                 bias_source="rotate_mix", bias_batch="geometry", vector_calibration=True),
    "subtype_cal_single": Recipe(bias_source="baseline", subtype_calibration=True),
    "subtype_cal_flip": Recipe(flips=True, bias_source="bilinear_flip", subtype_calibration=True),
    "dual_flip": Recipe(dual=True),
    "dual_gate": Recipe(dual=True, gated=True),
    "agree_flip": Recipe(flips=True, fusion="agreement"),
    "agree_gate": Recipe(flips=True, gated=True, fusion="agreement"),
    "consensus_flip": Recipe(flips=True, fusion="consensus"),
    "log_pool": Recipe(flips=True, fusion="log_pool"),
    "rotate_cal": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                         bias_source="rotate_mix", bias_batch="geometry"),
    "rotate_subtype_cal": Recipe(flips=True, gated=True, view_kind="rotate_flip",
                                 bias_source="rotate_mix", bias_batch="geometry",
                                 subtype_calibration=True),
    "subtype_cal_uniform": Recipe(flips=True, anchor=0.25, bias_source="flip_uniform",
                                  subtype_calibration=True, bias_batch="refinement"),
}


def aligned_oca(layer, x):
    with torch.amp.autocast(x.device.type, enabled=False):
        gx, gy = _diffs(x.float())
        k = layer.window
        directions = gx, gy, (gx + gy) / math.sqrt(2), (gx - gy) / math.sqrt(2)
        e = torch.stack([F.avg_pool2d(g.abs(), k, 1, k // 2, count_include_pad=False)
                         for g in directions], dim=1)
        dom = e.max(1).values / e.sum(1).clamp_min(1e-6)
        w = torch.sigmoid((dom - dom.mean((2, 3), keepdim=True)) /
                          (dom.std((2, 3), keepdim=True) + 1e-5))
    return x + layer.scale[None, :, None, None] * x * w.to(x.dtype)


def reflect_padding(conv):
    h, w = conv.padding
    conv.padding_mode = "reflect"
    conv._reversed_padding_repeated_twice = (w, w, h, h)



def tensor_direction_weight(moments, window):
    jxx, jyy, jxy = [F.avg_pool2d(moment, window, 1, window // 2, count_include_pad=False)
                     for moment in moments]
    discriminant = ((jxx - jyy).square() + 4 * jxy.square()).add(1e-12).sqrt()
    concentration = discriminant / (jxx + jyy + 1e-5)
    normalized = (concentration - concentration.mean((-2, -1), keepdim=True)) / (
        concentration.std((-2, -1), keepdim=True) + 1e-5
    )
    return normalized.sigmoid()


def tensor_oca(layer, x, window):
    with torch.amp.autocast(x.device.type, enabled=False):
        gx, gy = _diffs(x.float())
        weight = tensor_direction_weight((gx.square(), gy.square(), gx * gy), window)
    return x + layer.scale[None, :, None, None] * x * weight.to(x.dtype)


def build(recipe, num_classes=3):
    model = convnext_tiny_cle_oca_strip(num_classes)
    for stage in (1, 2):
        layer = getattr(model, f"oca{stage}")
        if recipe.tensor_window:
            layer.forward = lambda x, current=layer: tensor_oca(current, x, recipe.tensor_window)
        elif recipe.normalized_oca:
            layer.forward = lambda x, current=layer: aligned_oca(current, x)
    if recipe.reflect_dose:
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                reflect_padding(block.dose.h)
                reflect_padding(block.dose.v)
    return model


@torch.no_grad()
def apply_gains(model, recipe):
    for stage in (1, 2):
        if hasattr(model, f"oca{stage}"):
            getattr(model, f"oca{stage}").scale.mul_(recipe.oca_gain)
    for block in model.stages[2]:
        if hasattr(block, "dose"):
            block.dose.scale.mul_(recipe.dose_gain)


def image_views(x, kind, rotation_degrees=10):
    if kind == "flip":
        return [x.flip(dims) for dims in ((-1,), (-2,), (-1, -2))]
    if kind == "shift":
        pad = 8
        h, w = x.shape[-2:]
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        return [padded[..., y:y+h, z:z+w] for y, z in ((0, 8), (16, 8), (8, 0), (8, 16))]
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import rotate
    pad = 32 if rotation_degrees > 10 else 24
    h, w = x.shape[-2:]
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    rotation = [rotate(padded, angle, interpolation=InterpolationMode.BILINEAR)
                [..., pad:pad+h, pad:pad+w] for angle in (-rotation_degrees, rotation_degrees)]
    return rotation + ([x.flip((-1,))] if kind == "rotate_flip" else [])


def enable_flips(model, recipe, weights=None, class_thresholds=None):
    if recipe.cascade:
        enable_cascade(model, recipe, weights)
        return
    forward = model.forward
    model.extra_views = 0

    def averaged(x):
        original = forward(x).float().softmax(1)
        selected = None
        if recipe.gated:
            confidence, labels = original.max(1)
            threshold = (original.new_tensor(class_thresholds)[labels]
                         if class_thresholds is not None else recipe.gate_confidence)
            selected = confidence < threshold
        subset = x[selected] if selected is not None else x
        if not subset.shape[0]:
            return original.clamp_min(1e-30).log()
        base = original[selected] if selected is not None else original
        views = image_views(subset, recipe.view_kind, recipe.rotation_degrees)
        if weights is None:
            anchor = recipe.anchor
            extra_weights = [(1 - anchor) / len(views)] * len(views)
        else:
            learned = base.new_tensor(weights)
            anchor, extra_weights = learned[0], learned[1:]
        mixture = anchor * base
        if recipe.fusion == "mean":
            for view, weight in zip(views, extra_weights, strict=True):
                mixture += forward(view).float().softmax(1) * weight
        else:
            probabilities = torch.stack([forward(view).float().softmax(1) for view in views])
            if recipe.fusion == "log_pool":
                logits = anchor * base.clamp_min(1e-30).log()
                logits += (1 - anchor) * probabilities.clamp_min(1e-30).log().mean(0)
                mixture = logits.softmax(1)
            else:
                pivot = base if recipe.fusion == "agreement" else probabilities.median(0).values
                distance = (probabilities - pivot).abs().sum(2, keepdim=True)
                view_weights = (-distance).softmax(0)
                mixture += (1 - anchor) * (view_weights * probabilities).sum(0)
        if selected is not None:
            original[selected] = mixture
        else:
            original = mixture
        model.extra_views += len(views) * subset.shape[0]
        return original.clamp_min(1e-30).log()

    model.forward = averaged


def enable_cascade(model, recipe, weights):
    forward = model.forward
    model.extra_views = 0

    def averaged(x):
        original = forward(x).float().softmax(1)
        first_mask = original.amax(1) < recipe.gate_confidence
        if not first_mask.any():
            return original.clamp_min(1e-30).log()

        base = original[first_mask]
        subset = x[first_mask]
        horizontal_image = subset.flip((-1,))
        horizontal = forward(horizontal_image).float().softmax(1)
        if weights is None:
            mixture = (base + horizontal) * 0.5
        else:
            mixture = (weights[0] * base + weights[3] * horizontal) / (weights[0] + weights[3])
        model.extra_views += subset.shape[0]

        second_mask = (base.argmax(1) != horizontal.argmax(1)) | (mixture.amax(1) < 0.9)
        if second_mask.any():
            unresolved = subset[second_mask]
            if recipe.view_kind == "flip":
                vertical = unresolved.flip((-2,))
                extra_views = (vertical, vertical.flip((-1,)))
            else:
                extra_views = image_views(unresolved, recipe.view_kind, recipe.rotation_degrees)
            extras = [forward(v).float().softmax(1) for v in extra_views]
            if weights is None:
                mixture[second_mask] = (0.5 * base[second_mask] + horizontal[second_mask] / 6
                                        + extras[0] / 6 + extras[1] / 6)
            else:
                anchor, left, right, reflection = weights
                mixture[second_mask] = (anchor * base[second_mask] + reflection * horizontal[second_mask]
                                        + left * extras[0] + right * extras[1])
            model.extra_views += 2 * unresolved.shape[0]
        original[first_mask] = mixture
        return original.clamp_min(1e-30).log()

    model.forward = averaged


def enable_soft_cam(model, amount):
    forward = model.forward
    model.register_buffer("rgb_mean", torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
    model.register_buffer("rgb_std", torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)
    model.extra_views = 0

    def refined(x):
        feat = x
        for i in range(4):
            feat = model.stages[i](model.downsample_layers[i](feat))
            if i in model.oca_ids:
                feat = getattr(model, f"oca{i}")(feat)
        logits = model.head(model.norm(feat.mean((-2, -1))))
        mixture = logits.float().softmax(1) @ model.head.weight.float()
        heat = (feat.float() * mixture[:, :, None, None]).sum(1, keepdim=True).relu()
        heat = F.interpolate(heat, size=x.shape[-2:], mode="bilinear", align_corners=False)
        heat = heat - heat.amin((-2, -1), keepdim=True)
        heat = heat / heat.amax((-2, -1), keepdim=True).clamp_min(1e-8)
        raw = x * model.rgb_std + model.rgb_mean
        raw = (raw * (1 + amount * heat)).clamp(0, 1)
        model.extra_views += x.shape[0]
        return forward((raw - model.rgb_mean) / model.rgb_std)

    model.forward = refined



def enable_dual(model, gated):
    base = model.forward
    model.extra_views = 0

    def blend(x):
        bilinear = x[:, :3]
        bicubic = x[:, 3:] if x.shape[1] == 6 else bilinear
        original = base(bilinear).float().softmax(1)
        if gated:
            selected = original.amax(1) < 0.99
            first, second = bilinear[selected], bicubic[selected]
            if not first.shape[0]:
                return original.clamp_min(1e-30).log()
            probability = (0.75 * original[selected] + 0.25 * base(second).float().softmax(1)) * 0.5
            for dims in ((-1,), (-2,), (-1, -2)):
                probability += base(first.flip(dims)).float().softmax(1) / 6
            original[selected] = probability
            model.extra_views += 4 * first.shape[0]
        else:
            probability = 0.75 * original + 0.25 * base(bicubic).float().softmax(1)
            probability *= 0.5
            for dims in ((-1,), (-2,), (-1, -2)):
                probability += (0.75 * base(bilinear.flip(dims)).float().softmax(1) +
                                0.25 * base(bicubic.flip(dims)).float().softmax(1)) / 6
            original = probability
            model.extra_views += 7 * x.shape[0]
        return original.clamp_min(1e-30).log()

    model.forward = blend

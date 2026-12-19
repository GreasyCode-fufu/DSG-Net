"""Directional agreement and locally steered context for DSG-Net."""
import torch
from torch import nn
from torch.nn import functional as F

from models.dsg_round3_spectral import SPECTRAL, SpectralDOSE, SpectralOCA

RESOLVED = ("r3_high_control", "r3_high_joint")

EMA_RESTART = ("r3_ema_control", "r3_ema_joint")

SMALL = ("r3_small_control", "r3_small_joint")

HIERARCHY = ("r3_hierarchy_aux", "r3_hierarchy_lesion", "r3_hierarchy_full")

ORIENTATION_RESTART = ("r3_restart_control", "r3_restart_joint")
ORIENTATION_AUGMENTED = ("r3_augmented_control", "r3_augmented_joint")
ORIENTATION = ("r3_orient_control", "r3_orient_oca", "r3_orient_dose", "r3_orient_joint",
               *ORIENTATION_AUGMENTED, *ORIENTATION_RESTART, *SPECTRAL, *EMA_RESTART, *RESOLVED)


def is_orientation_parameter(name):
    return ".r3_orientation." in name or name.startswith("r3_hierarchy.")


def tensors(x, size):
    padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
    gx = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) * 0.5
    gy = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) * 0.5
    moments = torch.cat((gx.square() + gy.square(), gx.square() - gy.square(), 2 * gx * gy), 1)
    trace, cosine, sine = F.avg_pool2d(moments, size, 1, size // 2,
                                      count_include_pad=False).chunk(3, 1)
    return trace, cosine / (trace + 1e-5), sine / (trace + 1e-5)


class AngularAgreement(nn.Module):
    """Separate orientations that persist across scales from local angular disorder."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(2, width, 1, 1))

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = x.float()
            trace, short_c, short_s = tensors(f, 3)
            _, long_c, long_s = tensors(f, 7)
            agreement = short_c * long_c + short_s * long_s
            disorder = short_c.square() + short_s.square() - agreement
            evidence = torch.stack((agreement, disorder))
            evidence = evidence - evidence.mean((-2, -1), keepdim=True)
            confidence = trace / (trace + trace.mean((-2, -1), keepdim=True) + 1e-5)
            correction = confidence * (evidence * self.gain[:, None]).sum(0)
        return x * correction.to(x.dtype)


def oriented_difference(x, size, dy, dx):
    height, width = x.shape[-2:]
    padded = F.pad(x, (size,) * 4, mode="reflect")

    def shifted(distance):
        row = size + dy * distance
        col = size + dx * distance
        return padded[..., row:row + height, col:col + width]

    # Centered symmetric support separates the near and farther context along one axis.
    near = (shifted(1) + shifted(-1)) * 0.5
    far = (shifted(size) + shifted(-size)) * 0.5
    return near - far


class SteeredStrips(nn.Module):
    """Blend four locally steered strip differences using the gradient tangent."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(width, 1, 1))

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = x.float()
            trace, cosine, sine = tensors(f, 5)
            confidence = trace / (trace + trace.mean((-2, -1), keepdim=True) + 1e-5)
            axes = (-cosine, cosine, -sine, sine)
            directions = ((0, 1), (1, 0), (1, 1), (1, -1))
            response = sum(orientation * oriented_difference(f, 3, *direction)
                           for orientation, direction in zip(axes, directions))
            result = 0.5 * self.gain * confidence * response
        return result.to(x.dtype)


def _attach(layer, correction):
    previous = layer.forward
    layer.r3_orientation = correction
    layer.forward = lambda x: previous(x) + layer.r3_orientation(x)


def attach_orientation(model, name):
    oca_type = SpectralOCA if name in (*SPECTRAL, "r3_small_joint", "r3_high_joint") else AngularAgreement
    dose_type = SpectralDOSE if name in (*SPECTRAL, "r3_small_joint", "r3_high_joint") else SteeredStrips
    if name.endswith(("_oca", "_joint")):
        for layer in (model.oca1, model.oca2):
            _attach(layer, oca_type(layer.scale.numel()))
    if name.endswith(("_dose", "_joint")):
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                _attach(block.dose, dose_type(block.dose.scale.numel()))
    return model

class FineEvidence(nn.Module):
    """Predict named CLE subtypes from OCA and the final ConvNeXt descriptor."""

    def __init__(self, final_width):
        super().__init__()
        self.middle = nn.Sequential(nn.LayerNorm(final_width // 2),
                                    nn.Linear(final_width // 2, 128), nn.GELU())
        self.final = nn.Sequential(nn.LayerNorm(final_width),
                                   nn.Linear(final_width, 128), nn.GELU())
        self.classifier = nn.Linear(256, 5)
        self.gain = nn.Parameter(torch.zeros(2))

    def forward(self, final, middle):
        return self.classifier(torch.cat((self.middle(middle), self.final(final)), dim=1))

    def fuse(self, coarse, fine, name):
        # Train taxonomy order: atrophy, intestinal metaplasia, normal, dysplasia, cancer.
        benign = torch.logsumexp(fine[:, :2], 1)
        malignant = torch.logsumexp(fine[:, 3:], 1)
        lesion_delta = 2 * (malignant - benign).tanh() * self.gain[0].tanh()
        lesion = torch.logsumexp(coarse[:, :2], 1) - coarse[:, 2]
        subtype = coarse[:, 1] - coarse[:, 0] + lesion_delta
        if name == "r3_hierarchy_full":
            normal_delta = torch.logaddexp(benign, malignant) - fine[:, 2]
            lesion = lesion + 2 * normal_delta.tanh() * self.gain[1].tanh()
        mass = F.logsigmoid(lesion)
        return torch.stack((mass + F.logsigmoid(-subtype), mass + F.logsigmoid(subtype),
                            F.logsigmoid(-lesion)), dim=1)


def attach_hierarchy(model, name):
    model.r3_hierarchy = FineEvidence(model.head.in_features)
    forward = model.forward
    pool = model.pool_features

    def describe(x, middle):
        final = pool(x, middle)
        model._sub_logits = model.r3_hierarchy(final, middle.mean((-2, -1)))
        return final

    def with_subtype(x):
        coarse = forward(x)
        if name == "r3_hierarchy_aux":
            return coarse
        fine = model._sub_logits
        return model.r3_hierarchy.fuse(coarse.float(), fine.float(), name)

    model.pool_features = describe
    model.forward = with_subtype
    return model

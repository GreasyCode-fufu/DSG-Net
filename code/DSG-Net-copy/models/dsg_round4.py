"""Trainable, orientation-conditioned OCA and DOSE modules for round four."""
import torch
from torch import nn
from torch.nn import functional as F

from models.dsg_round3 import tensors

R4_MODULES = ("r4_oca", "r4_dose", "r4_joint")
R4_DIHEDRAL = ("r4_dihedral", "r4_dihedral_joint")
R4_PRIOR = ("r4_prior", "r4_prior_joint")
R4_RESTART = ("r4_plain", "r4_dsg", *R4_MODULES, *R4_DIHEDRAL, *R4_PRIOR)
R4_EQUIV = ("r4_equiv_control", "r4_equiv_map", "r4_equiv_joint")
R4_DISTILL = ("r4_distill_raw", "r4_distill_turn", "r4_distill_joint")
R4_ARCHIVE = ("r4_historical_oca", "r4_historical_dose")


def is_round4_parameter(name):
    return ".r4_adapter." in name


class OCADirectionVariation(nn.Module):
    """Use local edge-direction variation to complement OCA concentration."""

    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(3, channels, 1, 1))

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = x.float()
            strength, cosine, sine = tensors(f, 3)
            _, c_wide, s_wide = tensors(f, 7)
            coherence = cosine.square() + sine.square()
            field = torch.stack((cosine, sine), dim=1)
            wider = torch.stack((c_wide, s_wide), dim=1)
            contrast = (field - wider).square().sum(1)
            local_direction_change = F.avg_pool2d(coherence, 5, 1, 2, count_include_pad=False)
            local_direction_change = local_direction_change - wider.square().sum(1)
            mean_strength = strength.mean((-2, -1), keepdim=True)
            support = strength / (strength + mean_strength + 1e-5)
            summary = torch.stack((coherence, contrast, local_direction_change))
            centered = summary - summary.mean((-2, -1), keepdim=True)
            residual = (self.gain[:, None] * centered).sum(0) * support
        return x * residual.to(x.dtype)


class DirectionalDOSE(nn.Module):
    """Learn axial and true diagonal strip responses with local tangent steering."""

    def __init__(self, channels):
        super().__init__()
        # Entries are offsets on a three-tap line in the shared 3x3 footprint.
        supports = ((3, 4, 5), (1, 4, 7), (0, 4, 8), (2, 4, 6))
        indices = torch.as_tensor(supports)
        self.register_buffer("basis", F.one_hot(indices, num_classes=9).float(), persistent=False)
        self.taps = nn.Parameter(torch.tensor([0.5, -1., 0.5]).repeat(channels, 4, 1))
        self.scales = nn.Parameter(torch.zeros(channels, 4, 1, 1))
        self.gain = nn.Parameter(torch.zeros(channels, 1, 1))
        self.channels = channels

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            strength, a, b = tensors(x.float(), 5)
            support = strength / (strength + strength.mean((-2, -1), keepdim=True) + 1e-5)
            tangent = torch.stack((-a, a, -b, b), dim=2)
            alignment = (2.2 * tangent).softmax(2)
            mix = (self.scales + 1.6 * tangent.abs()).sigmoid()
        # Remove the DC term so both strip scales respond to structure.
        taps = self.taps - self.taps.mean(dim=-1, keepdim=True)
        kernel = torch.einsum("cij,ijk->cik", taps, self.basis).reshape(-1, 1, 3, 3)
        k = kernel.to(x.dtype)
        near = F.conv2d(F.pad(x, (1,) * 4, mode="reflect"), k, groups=self.channels)
        far = F.conv2d(F.pad(x, (2,) * 4, mode="reflect"), k, groups=self.channels, dilation=2)
        shape = (len(x), self.channels, 4, *x.shape[-2:])
        fused = torch.lerp(near.reshape(shape), far.reshape(shape), mix.to(near.dtype))
        out = (alignment.to(fused.dtype) * fused).sum(2)
        return out * (support * self.gain).to(out.dtype)


def attach_round4(model, name):
    targets = []
    if name in ("r4_oca", "r4_joint", "r4_dihedral_joint", "r4_prior_joint", "r4_distill_joint", "r4_equiv_joint"):
        targets.extend((layer, OCADirectionVariation) for layer in (model.oca1, model.oca2))
    if name in ("r4_dose", "r4_joint", "r4_dihedral_joint", "r4_prior_joint", "r4_distill_joint", "r4_equiv_joint"):
        targets.extend((block.dose, DirectionalDOSE)
                       for block in model.stages[2] if hasattr(block, "dose"))
    for layer, branch in targets:
        original = layer.forward
        layer.r4_adapter = branch(layer.scale.numel())
        layer.forward = lambda x, block=layer, base=original: base(x) + block.r4_adapter(x)
    return model

"""Zero-initialized multiscale residuals for the existing DSG-Net modules."""
import torch
from torch import nn
from torch.nn import functional as F

FROM_IMAGENET = ("r2_full_reference", "r2_full_decay", "r2_full_joint")
CONSISTENCY = ("r2_kd_tail", "r2_kd_oca", "r2_kd_dose", "r2_kd_joint")
HIGH_RESOLUTION = ("r2_high_tail", "r2_high_oca", "r2_high_dose", "r2_high_joint")
ATTENTION = ("r2_attn_spatial", "r2_attn_texture", "r2_attn_joint")
HARD_SAMPLING = ("r2_hard_uniform", "r2_hard_tail", "r2_hard_joint")
RELATIONS = ("r2_rel_oca", "r2_rel_joint")
MEMORY_TEACHER = ("r2_memory_distill", "r2_memory_joint")
CROSS = ("r2_cross_self", "r2_cross_tail", "r2_cross_joint", "r2_cross_mixed_joint", *RELATIONS, *MEMORY_TEACHER)
ROUND2 = ("r2_tail", "r2_oca", "r2_dose", "r2_joint", *CONSISTENCY, *HIGH_RESOLUTION, *ATTENTION,
          *HARD_SAMPLING, *CROSS)


def is_round2_parameter(name):
    return ".r2_residual." in name or name.startswith("r2_pool.")


def smooth(x, kernel, padding):
    return F.avg_pool2d(x, kernel, stride=1, padding=padding, count_include_pad=False)


class CoherenceResidual(nn.Module):
    """Distinguish persistent orientation from fine texture with opposing scales."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, channels))

    @staticmethod
    def coherence(x_gradient, y_gradient, window):
        pad = window // 2
        x_energy = smooth(x_gradient.square(), window, pad)
        y_energy = smooth(y_gradient.square(), window, pad)
        cross = smooth(x_gradient * y_gradient, window, pad)
        energy = x_energy + y_energy
        anisotropy = ((x_energy - y_energy).square() + 4 * cross.square() + 1e-10).sqrt()
        return anisotropy / (energy + 1e-5), energy

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = F.pad(x.float(), (1,) * 4, mode="reflect")
            grad_x = (f[..., 1:-1, 2:] - f[..., 1:-1, :-2]) * 0.5
            grad_y = (f[..., 2:, 1:-1] - f[..., :-2, 1:-1]) * 0.5
            fine, energy = self.coherence(grad_x, grad_y, 3)
            coarse, _ = self.coherence(grad_x, grad_y, 7)
            relative_energy = energy / (energy.mean((-2, -1), keepdim=True) + 1e-5)
            reliability = relative_energy / (1 + relative_energy)
            gate = self.weight[0, :, None, None] * (fine - coarse)
            persistence = coarse - coarse.mean((-2, -1), keepdim=True)
            gate = (gate + self.weight[1, :, None, None] * persistence) * reliability
        return (x * gate.to(x.dtype))


class StripBandResidual(nn.Module):
    """Route horizontal and vertical bands using local directional detail."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, channels))

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = x.float()
            horizontal = smooth(f, (1, 3), (0, 1)) - smooth(f, (1, 9), (0, 4))
            vertical = smooth(f, (3, 1), (1, 0)) - smooth(f, (9, 1), (4, 0))
            h_energy = smooth(horizontal.abs(), 3, 1)
            v_energy = smooth(vertical.abs(), 3, 1)
            combined = h_energy + v_energy + 1e-5
            residual = (self.weight[0, :, None, None] * horizontal * h_energy / combined
                        + self.weight[1, :, None, None] * vertical * v_energy / combined)
        return residual.to(x.dtype)


class AttentionPooling(nn.Module):
    """Mean pooling plus learned spatial weighting from OCA and final features."""

    def __init__(self, channels, use_texture):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels))
        self.use_texture = use_texture
        if use_texture:
            self.texture = nn.Parameter(torch.zeros(()))

    def forward(self, x, middle):
        with torch.amp.autocast(x.device.type, enabled=False):
            f = x.float()
            spatial = f / (f.square().mean(1, keepdim=True) + 1e-5).sqrt()
            logits = (spatial * self.weight[None, :, None, None]).sum(1)
            if self.use_texture:
                m = middle.float()
                band = m - smooth(m, 3, 1)
                energy = F.adaptive_avg_pool2d(band.square().mean(1, keepdim=True), x.shape[-2:])
                energy = energy[:, 0] / (energy.mean((-2, -1), keepdim=True)[:, 0] + 1e-5)
                logits = logits + self.texture * torch.log1p(energy)
            weights = logits.flatten(1).softmax(1) - 1 / (x.shape[-2] * x.shape[-1])
            correction = (f.flatten(2) * weights[:, None]).sum(-1)
        return x.mean([-2, -1]) + correction.to(x.dtype)


def _install(layer, residual):
    forward = layer.forward
    layer.r2_residual = residual
    layer.forward = lambda x: forward(x) + layer.r2_residual(x)


def attach_round2(model, variant):
    if variant.endswith(("_oca", "_joint")):
        for index in (1, 2):
            block = getattr(model, f"oca{index}")
            _install(block, CoherenceResidual(block.scale.numel()))
    if variant.endswith(("_dose", "_joint")):
        for block in model.stages[2]:
            if hasattr(block, "dose"):
                _install(block.dose, StripBandResidual(block.dose.scale.numel()))
    if variant in ATTENTION:
        model.r2_pool = AttentionPooling(model.head.in_features, variant != "r2_attn_spatial")
        model.pool_features = lambda x, middle: model.r2_pool(x, middle)
    return model

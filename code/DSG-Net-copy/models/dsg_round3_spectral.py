"""Phase-preserving multiscale Haar responses for the original DSG modules."""
import torch
from torch import nn
from torch.nn import functional as F

SPECTRAL = ("r3_spectral_oca", "r3_spectral_dose", "r3_spectral_joint")


def haar_detail(x, step):
    h, w = x.shape[-2:]
    x = F.pad(x, (step,) * 4, mode="reflect")
    tl = x[..., :h, :w]
    tr = x[..., :h, 2 * step:2 * step + w]
    bl = x[..., 2 * step:2 * step + h, :w]
    br = x[..., 2 * step:2 * step + h, 2 * step:2 * step + w]
    return torch.stack(((tl - tr + bl - br) * 0.5,
                        (tl + tr - bl - br) * 0.5,
                        (tl - tr - bl + br) * 0.5), dim=1)


def detail_energy(bands):
    shape = bands.shape
    energy = F.avg_pool2d(bands.square().flatten(1, 2), 3, 1, 1, count_include_pad=False)
    return energy.reshape(shape)


class SpectralOCA(nn.Module):
    """Use changes in the mixture of horizontal, vertical and diagonal details."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(2, width, 1, 1))

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            signal = x.float()
            fine = detail_energy(haar_detail(signal, 1))
            coarse = detail_energy(haar_detail(signal, 2))
            fine_energy = fine.sum(1, keepdim=True)
            coarse_energy = coarse.sum(1, keepdim=True)
            fine_profile = fine / (fine_energy + 1e-5)
            coarse_profile = coarse / (coarse_energy + 1e-5)
            spectral_variation = (fine_profile - coarse_profile).square().sum(1)
            structural_concentration = coarse_profile.square().sum(1)
            evidence = torch.stack((spectral_variation, structural_concentration))
            evidence = evidence - evidence.mean((-2, -1), keepdim=True)
            activity = (fine_energy + coarse_energy).squeeze(1)
            reliability = activity / (activity + activity.mean((-2, -1), keepdim=True) + 1e-5)
            response = (evidence * self.gain[:, None]).sum(0) * reliability
        return x * response.to(x.dtype)


class SpectralDOSE(nn.Module):
    """Route six signed detail bands with local spectral energy and a channelwise filter."""

    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(width, 1, 1))
        self.mix = nn.Conv2d(6 * width, width, 1, groups=width, bias=False)
        nn.init.constant_(self.mix.weight, 1.)

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            signal = x.float()
            bands = torch.cat((haar_detail(signal, 1), haar_detail(signal, 3)), 1)
            power = detail_energy(bands)
            fraction = (power + 1e-6) / (power.sum(1, keepdim=True) + 6e-6)
            response = (fraction * bands).transpose(1, 2).flatten(1, 2)
        response = self.mix(response.to(x.dtype))
        return self.gain.to(response.dtype) * response

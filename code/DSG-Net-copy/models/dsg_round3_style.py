"""Training-only CLE style variation before the OCA and DOSE stages."""
import torch
from torch.nn import functional as F

STYLE = ("r3_style_control", "r3_style_stat", "r3_style_low")


def mix_statistics(x, low_frequency=False):
    with torch.amp.autocast(x.device.type, enabled=False):
        main = x.float()
        source = F.avg_pool2d(main, 5, 1, 2, count_include_pad=False) if low_frequency else main
        # Detached statistics avoid teaching the backbone to cancel style perturbations.
        mean = source.mean((-2, -1), keepdim=True).detach()
        variance = source.var((-2, -1), keepdim=True, correction=0).detach()
        std = (variance + 1e-6).sqrt()
        permutation = torch.randperm(len(source), device=source.device)
        interpolation = torch.distributions.Beta(0.3, 0.3).sample((len(source), 1, 1, 1)).to(source.device)
        interpolation = (0.55 if low_frequency else 0.75) * interpolation
        mixed_mean = torch.lerp(mean, mean[permutation], interpolation)
        mixed_std = torch.lerp(std, std[permutation], interpolation)
        mixed = (source - mean) * (mixed_std / std) + mixed_mean
        return (main + mixed - source).to(x.dtype)


def attach_style(model, name):
    if name == "r3_style_control":
        return model
    low_frequency = name == "r3_style_low"

    def perturb(module, _inputs, output):
        if not module.training or len(output) <= 1 or torch.rand(()) >= 0.5:
            return output
        return mix_statistics(output, low_frequency)

    for stage in (model.stages[0], model.stages[1]):
        stage.register_forward_hook(perturb)
    return model

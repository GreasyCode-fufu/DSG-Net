"""Weakly supervised local evidence from the existing OCA feature map."""
import torch
from torch import nn
from torch.nn import functional as F

MIL = ("r3_mil_aux", "r3_mil_mean", "r3_mil_soft")


class EvidencePool(nn.Module):
    def __init__(self, width, num_classes, spatial):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(width, 96, 1), nn.GroupNorm(8, 96), nn.GELU(),
                                     nn.Conv2d(96, 96, 3, padding=1, groups=96),
                                     nn.GELU(), nn.Dropout2d(0.12), nn.Conv2d(96, num_classes, 1))
        self.spatial = spatial
        self.gain = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        pixels = self.encoder(x).float().flatten(2)
        if not self.spatial:
            return pixels.mean(2)
        # Smoothly emphasize regions with relevant evidence without a single max patch.
        center = pixels.mean(2, keepdim=True)
        attention = (0.7 * (pixels - center)).softmax(2)
        pooled = (pixels * attention).sum(2)
        return 0.5 * (pooled + center.squeeze(2))

    def fuse(self, global_logits, regions):
        subtype = global_logits[:, 1] - global_logits[:, 0]
        lesion = torch.logsumexp(global_logits[:, :2], 1) - global_logits[:, 2]
        regional_subtype = (regions[:, 1] - regions[:, 0]) * 0.5
        regional_lesion = (torch.logsumexp(regions[:, :2], 1) - regions[:, 2]) * 0.5
        subtype += 2.0 * self.gain[0].tanh() * regional_subtype.tanh()
        lesion += 2.0 * self.gain[1].tanh() * regional_lesion.tanh()
        mass = F.logsigmoid(lesion)
        return torch.stack((mass + F.logsigmoid(-subtype), mass + F.logsigmoid(subtype),
                            F.logsigmoid(-lesion)), 1)


def attach_mil(model, name):
    model.r3_mil = EvidencePool(model.head.in_features // 2, model.head.out_features,
                                name != "r3_mil_mean")
    pool = model.pool_features
    forward = model.forward

    def with_regions(x, middle):
        if name != "r3_mil_aux" or model.training:
            model._coarse_aux = model.r3_mil(middle)
        return pool(x, middle)

    def combine(x):
        primary = forward(x)
        if name == "r3_mil_aux":
            return primary
        return model.r3_mil.fuse(primary.float(), model._coarse_aux)

    model.pool_features = with_regions
    model.forward = combine
    return model

"""Warm-start DSG modules with spatially aligned orientation consistency."""
import torch
from torch.nn import functional as F


def make_epoch(map_weight):
    def train(model, optimizer, data_loader, device, epoch, scaler=None, **kwargs):
        model.train()
        count, correct, total = 0, 0, 0.
        for index, (x, y, *_) in enumerate(data_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            rotation = (1, 3, 2)[(index + epoch) % 3]
            turned = torch.rot90(x, rotation, (-2, -1))
            optimizer.zero_grad(set_to_none=True)
            maps = []
            hook = (model.oca2.register_forward_hook(lambda _m, _i, out: maps.append(out))
                    if map_weight else None)
            try:
                with torch.amp.autocast(device.type, enabled=scaler is not None):
                    raw = model(x).float()
                    alternate = model(turned).float()
            finally:
                if hook is not None:
                    hook.remove()
            loss = 0.4 * F.cross_entropy(raw, y) + 0.6 * F.cross_entropy(alternate, y)
            if map_weight:
                source = F.normalize(maps[0].detach().float(), dim=1, eps=1e-5)
                aligned = torch.rot90(maps[1].float(), -rotation, (-2, -1))
                aligned = F.normalize(aligned, dim=1, eps=1e-5)
                # Ignore the rotated boundary cells affected by stride or padding.
                loss += map_weight * (1 - (source[..., 1:-1, 1:-1] *
                                          aligned[..., 1:-1, 1:-1]).sum(1)).mean()
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += float(loss.detach()) * len(y)
            correct += int(raw.argmax(1).eq(y).sum())
            count += len(y)
        return total / count, correct / count, None

    return train

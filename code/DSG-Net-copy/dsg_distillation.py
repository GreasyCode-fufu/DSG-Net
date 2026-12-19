"""Distill reliable flip-averaged DSG predictions into a single-view student."""
import torch
from torch.nn import functional as F

from models.dsg_tuning import Recipe, build, image_views


def make_distillation_epoch(weights, view_kind="flip"):
    teacher = build(Recipe())
    teacher.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    teacher.eval().requires_grad_(False)

    def epoch_run(model, optimizer, data_loader, device, epoch, scaler=None, **kwargs):
        del kwargs
        teacher.to(device)
        model.train()
        total_loss, total_correct, seen = 0.0, 0, 0
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast(device.type, enabled=scaler is not None):
                logits = teacher(images).float()
                probabilities = (logits / 2).softmax(1)
                uncertain = logits.softmax(1).amax(1) < 0.98
                subset = images[uncertain]
                if subset.shape[0]:
                    refined = 0.5 * probabilities[uncertain]
                    for view in image_views(subset, view_kind):
                        refined += (teacher(view).float() / 2).softmax(1) / 6
                    probabilities[uncertain] = refined
                alpha = torch.where(probabilities.argmax(1).eq(labels), 0.65, 0.10)
            with torch.amp.autocast(device.type, enabled=scaler is not None):
                y = model(images)
                hard = F.cross_entropy(y, labels, reduction="none")
                soft = F.kl_div((y.float() / 2).log_softmax(1), probabilities, reduction="none").sum(1) * 4
                loss = ((1 - alpha) * hard + alpha * soft).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            seen += labels.numel()
            total_loss += loss.item() * labels.numel()
            total_correct += y.argmax(1).eq(labels).sum().item()
        return total_loss / seen, total_correct / seen, None

    return epoch_run

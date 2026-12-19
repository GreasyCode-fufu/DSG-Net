"""Train clean-to-perturbed view consistency from the original DSG teacher."""
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F

from dsg_round2_fusion import read_bank
from dsg_round2_views import view_tensor
from models.dsg_tuning import Recipe, build

PERTURBATIONS = ("rot_m15", "rot_p15", "flip_h", "flip_v", "zoom_in", "zoom_out",
                 "contrast_low", "contrast_high", "edge_light")


def load_cached_targets(root, seed, recipe, original_sha):
    if recipe in ("r2_memory_distill","r2_memory_joint"):
        memory=read_bank(root/"memory_teacher",seed,"train")
        if (memory["metadata"]["checkpoint_sha256"]!=original_sha
                or not memory["metadata"].get("excluded_self_from_training_gallery")):
            raise ValueError("Unmatched or non-leave-one-out memory teacher")
        probability=softmax(memory["logits"][:,0],axis=1)
        targets={str(Path(path).resolve()):(prob,int(label))
                 for path,prob,label in zip(memory["paths"],probability,memory["labels"],strict=True)}
        meta={"memory":{"bank_sha256":memory["sha256"],"model":memory["metadata"]["model"]}}
        return targets,meta
    banks = {}
    if recipe in ("r2_cross_self", "r2_cross_mixed_joint"):
        self_view = read_bank(root/"self_teacher", seed, "train")
        if self_view["metadata"]["checkpoint_sha256"] != original_sha:
            raise ValueError("Self-teacher uses a different DSG checkpoint")
        weights = np.array([0.5, 1/6, 1/6, 1/6])
        probabilities = np.einsum("nvc,v->nc", softmax(self_view["logits"], axis=2), weights)
        banks["self"] = (self_view, probabilities)
    if recipe != "r2_cross_self":
        donor = read_bank(root/"cle_teacher", seed, "train")
        if not donor["metadata"].get("all_images_matched_donor_manifest"):
            raise ValueError("Unverified cross-architecture teacher")
        banks["cle"] = (donor, softmax(donor["logits"][:,0], axis=1))
    ref, result = next(iter(banks.values()))
    if len(banks) == 2:
        alt, cle = banks["cle"]
        if [Path(x).resolve() for x in ref["paths"]] != [Path(x).resolve() for x in alt["paths"]] or not np.array_equal(ref["labels"], alt["labels"]):
            raise ValueError("Teachers do not cover the same training samples")
        result = 0.4 * result + 0.6 * cle
    entries = {str(Path(path).resolve()):(prob, int(label))
               for path,prob,label in zip(ref["paths"],result,ref["labels"],strict=True)}
    meta = {name:{"bank_sha256":bank["sha256"],"model":bank["metadata"]["model"],
                  "checkpoint_sha256":bank["metadata"]["checkpoint_sha256"]}
            for name,(bank,_) in banks.items()}
    return entries, meta


def load_relations(root, seed, donor_sha):
    bank = read_bank(root/"cle_relations", seed, "train")
    if bank["metadata"]["checkpoint_sha256"] != donor_sha:
        raise ValueError("Relation extraction used a different CLE teacher")
    features = {str(Path(path).resolve()):vec for path,vec in zip(bank["paths"],bank["relation"],strict=True)}
    return features, bank["sha256"]


def relational_loss(student, teacher):
    student = F.normalize(student - student.mean(1,keepdim=True), dim=1)
    teacher = F.normalize(teacher - teacher.mean(1,keepdim=True), dim=1)
    s = student @ student.T
    t = teacher @ teacher.T
    return F.smooth_l1_loss(s,t,beta=0.15)


def make_epoch(weights, cached_targets=None, cached_relations=None):
    teacher = None
    targets = None
    relations = None
    if cached_targets is None:
        teacher = build(Recipe())
        teacher.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        teacher.eval().requires_grad_(False)

    def epoch(model, optimizer, data_loader, device, epoch, scaler=None, **kwargs):
        nonlocal targets, relations
        if teacher is not None:
            teacher.to(device)
        elif targets is None:
            data = data_loader.dataset
            names = [str(Path(p).resolve()) for p in data.images_path]
            if set(names) != set(cached_targets) or len(names) != len(cached_targets):
                raise ValueError("Training loader does not match the teacher cache")
            if any(cached_targets[path][1] != label
                   for path,label in zip(names,data.images_class,strict=True)):
                raise ValueError("Loader labels disagree with cache labels")
            p = np.array([cached_targets[p][0] for p in names], dtype=np.float32)
            targets = torch.as_tensor(p, device=device).clamp_min(1e-9).log()
            if cached_relations is not None:
                if set(names) != set(cached_relations):
                    raise ValueError("Teacher relation features do not exactly match the training files")
                matrix = np.stack([cached_relations[p] for p in names])
                relations = torch.as_tensor(matrix, device=device)
        model.train()
        total_loss, total_correct, seen, total_relations = 0.0, 0, 0, 0.0
        for batch_index, batch in enumerate(data_loader):
            images, labels = batch[:2]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            kind = PERTURBATIONS[(batch_index + epoch) % len(PERTURBATIONS)]
            alternate = view_tensor(images, kind)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast(device.type, enabled=scaler is not None):
                if targets is not None:
                    teacher_logits = targets[batch[2].to(device)]
                else:
                    teacher_input = images
                    if images.shape[-1] != 224:
                        teacher_input = F.interpolate(images, (224, 224), mode="bilinear",
                                                      align_corners=False, antialias=True)
                    teacher_logits = teacher(teacher_input).float()
                teacher_p = (teacher_logits / 3).softmax(1)
                agree = teacher_logits.argmax(1).eq(labels)
                weight = torch.where(agree, 0.65, 0.12)
            with torch.amp.autocast(device.type, enabled=scaler is not None):
                clean = model(images).float()
                if relations is not None:
                    intermediate = []
                    hook = model.oca2.register_forward_hook(
                        lambda _model, _inputs, fmap: intermediate.append(fmap.float().mean((-2,-1)))
                    )
                    try:
                        augmented = model(alternate).float()
                    finally:
                        hook.remove()
                else:
                    augmented = model(alternate).float()
                hard = 0.35 * F.cross_entropy(clean, labels, reduction="none")
                hard += 0.65 * F.cross_entropy(augmented, labels, reduction="none")
                consistent = F.kl_div((augmented / 3).log_softmax(1), teacher_p,
                                      reduction="none").sum(1) * 9
                anchor = F.kl_div((clean / 3).log_softmax(1), teacher_p, reduction="none").sum(1) * 9
                loss = ((1 - weight) * hard + weight * (0.8 * consistent + 0.2 * anchor)).mean()
            if relations is not None:
                penalty = relational_loss(intermediate[0], relations[batch[2].to(device)])
                loss = loss + 0.20 * penalty
                total_relations += penalty.detach().item() * labels.numel()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite consistency loss at epoch {epoch}")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            seen += labels.numel()
            total_loss += loss.item() * labels.numel()
            total_correct += clean.argmax(1).eq(labels).sum().item()
        summary = {"relation_loss":total_relations/seen} if relations is not None else None
        return total_loss / seen, total_correct / seen, summary

    return epoch

"""Batch-step parameter averaging for validation without changing optimizer weights."""
from contextlib import contextmanager

import torch


class BatchEMA:
    def __init__(self, model, optimizer, decay):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be between zero and one")
        self.source = model.state_dict()
        self.shadow = {name: value.clone() for name, value in self.source.items()}
        self.trainable = tuple(name for name, param in model.named_parameters() if param.requires_grad)
        self.buffers = tuple(name for name, _ in model.named_buffers() if name in self.source)
        self.steps = 0
        self.decay = decay
        optimizer.register_step_post_hook(self.update)

    @torch.no_grad()
    def update(self, _optimizer, _args, _kwargs):
        self.steps += 1
        weight = 1 - min(self.decay, (1 + self.steps) / (10 + self.steps))
        for name in self.trainable:
            self.shadow[name].lerp_(self.source[name], weight)
        for name in self.buffers:
            self.shadow[name].copy_(self.source[name])

    @contextmanager
    def validate(self):
        changed = (*self.trainable, *self.buffers)
        original = {name: self.source[name].clone() for name in changed}
        try:
            with torch.no_grad():
                for name in changed:
                    self.source[name].copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, snapshot in original.items():
                    self.source[name].copy_(snapshot)

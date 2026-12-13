"""Exponential moving averages for evaluation model weights."""

from __future__ import annotations

import copy

import torch


class ModelEMA:
    """Maintain an evaluation copy with exponentially averaged floating weights."""

    def __init__(self, model, decay):
        self.model, self.decay = copy.deepcopy(model).eval(), decay
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        current = model.state_dict()
        for name, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.lerp_(current[name].detach(), 1 - self.decay)
            else:
                value.copy_(current[name])

"""Validation-based stopping and resumable best-score tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Track meaningful validation gains while selecting the true maximum PQ."""

    patience: int = 5
    min_delta: float = 1e-3
    enabled: bool = True
    best_score: float = -math.inf
    best_epoch: int = 0
    reference_score: float = -math.inf
    stale: int = 0

    def __post_init__(self):
        if (
            self.patience < 1
            or not math.isfinite(self.min_delta)
            or self.min_delta < 0
        ):
            raise ValueError(
                "patience must be positive and min_delta finite and nonnegative"
            )

    def update(self, score, epoch):
        """Consume one validation event; return whether to save a new best model."""
        if not math.isfinite(score):
            raise FloatingPointError(
                f"Non-finite validation PQ in epoch {epoch}"
            )
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_epoch = float(score), epoch
        if score > self.reference_score + self.min_delta:
            self.reference_score, self.stale = float(score), 0
        else:
            self.stale += 1
        return improved

    @property
    def should_stop(self):
        return self.enabled and self.stale >= self.patience

    def state_dict(self):
        return {
            name: getattr(self, name)
            for name in (
                "best_score",
                "best_epoch",
                "reference_score",
                "stale",
            )
        }

    def load_state_dict(self, state):
        for name in ("best_score", "best_epoch", "reference_score", "stale"):
            setattr(self, name, state[name])

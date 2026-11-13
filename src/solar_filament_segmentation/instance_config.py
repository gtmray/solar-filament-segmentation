"""Settings for mask-first instance detection and optional crop refinement."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .config import Config
from .data.augmentation import AUGMENTATION_RECIPES


@dataclass
class InstanceConfig:
    """Control a single held-out-fold detector and refiner experiment."""

    data_root: str = ""
    output_root: str = "artifacts"
    checkpoint_root: str = "checkpoints"
    seed: int = 2026
    n_folds: int = 1
    yearly_val_start: str = "10-01"
    yearly_val_end: str = "01-31"
    yearly_train_start: str = "02-15"
    yearly_train_end: str = "09-16"
    fold: int = 0
    embargo_days: int = 3
    image_size: int = 1536
    max_detections: int = 100
    detector_epochs: int = 40
    refiner_epochs: int = 20
    refiner_samples: int = 2000
    crop_size: int = 384
    batch_size: int = 1
    refiner_batch_size: int = 8
    accumulation: int = 4
    workers: int = 4
    detector_lr: float = 1e-4
    refiner_lr: float = 3e-4
    weight_decay: float = 1e-4
    val_every: int = 2
    selection_images: int = 24
    patience: int = 8
    pretrained: bool = True
    resume: bool = True
    cuda_amp: bool = True
    smoke: bool = False
    pipeline_version: int = 1
    augmentation: str = "basic"

    def __post_init__(self) -> None:
        self.base_config()
        if self.augmentation not in AUGMENTATION_RECIPES:
            raise ValueError(
                f"augmentation must be one of {AUGMENTATION_RECIPES}"
            )
        for name in (
            "image_size",
            "max_detections",
            "detector_epochs",
            "crop_size",
            "refiner_samples",
            "batch_size",
            "refiner_batch_size",
            "accumulation",
            "val_every",
            "selection_images",
            "patience",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.image_size < 64 or self.image_size % 32:
            raise ValueError(
                "image_size must be at least 64 and divisible by 32"
            )
        if self.crop_size < 32 or self.crop_size % 32:
            raise ValueError(
                "crop_size must be at least 32 and divisible by 32"
            )
        if min(self.workers, self.embargo_days, self.refiner_epochs) < 0:
            raise ValueError(
                "workers, embargo_days and refiner_epochs must be nonnegative"
            )
        for name in ("detector_lr", "refiner_lr", "weight_decay"):
            if (
                not math.isfinite(getattr(self, name))
                or getattr(self, name) < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")

    def base_config(self) -> Config:
        """Reuse the existing preprocessing, split, and device contracts."""
        return Config(
            profile="smoke" if self.smoke else "competition",
            n_folds=self.n_folds,
            folds=(self.fold,),
            yearly_val_start=self.yearly_val_start,
            yearly_val_end=self.yearly_val_end,
            yearly_train_start=self.yearly_train_start,
            yearly_train_end=self.yearly_train_end,
            seed=self.seed,
            embargo_days=self.embargo_days,
            cuda_amp=self.cuda_amp,
        )

    def signature(self) -> dict:
        """Exclude machine-local output paths and the resume switch from identity."""
        signature = {
            key: value
            for key, value in asdict(self).items()
            if key
            not in {"data_root", "output_root", "checkpoint_root", "resume"}
        }
        # Preserve existing basic-recipe checkpoint identities.
        if self.augmentation == "basic":
            signature.pop("augmentation")
        return signature

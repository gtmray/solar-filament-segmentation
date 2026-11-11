"""Validated experiment settings and compute profiles."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .date_windows import yearly_windows
from .models.registry import (
    CUSTOM_ARCHITECTURE,
    SMP_ARCHITECTURES,
    resolve_model,
)


@dataclass
class Config:
    """Control the experiment, compute budget, and inference contract.

    Parameters
    ----------
    profile : str
        One of ``competition``, ``balanced``, or ``smoke``. Use
        ``Config.from_profile`` to apply preset values before overrides.
    data_root : str
        Extracted MAGFiLO dataset directory; empty enables discovery.
    output_root : str
        Reports, probability caches, and submissions directory.
    checkpoint_root : str
        Root directory for best and last model weights.
    diagram_root : str
        Root directory for saved PNG, PDF, and SVG figures.
    tile_size : int
        Native-resolution crop width/height; must be divisible by 32.
    encoders : tuple of str
        Encoder names for legacy single-architecture runs. Named models override these.
    models : tuple of str
        Independent named presets or ``smp:architecture:encoder`` specifications.
    ensemble : bool
        Calibrate and export an additional equal-weight cross-model ensemble.
    embargo_days : int
        Legacy setting; explicit yearly buffer windows determine separation.
    """

    profile: str = "competition"
    data_root: str = ""
    output_root: str = "artifacts"
    checkpoint_root: str = "checkpoints"
    diagram_root: str = "diagrams"
    seed: int = 2026
    n_folds: int = 1
    folds: tuple[int, ...] = (0,)
    # Inclusive month-day windows; dates outside them are buffer days.
    yearly_val_start: str = "10-01"
    yearly_val_end: str = "01-31"
    yearly_train_start: str = "02-01"
    yearly_train_end: str = "09-30"
    model_architecture: str = "residual_attention_unet_v1"
    encoders: tuple[str, ...] = ("resnet34", "resnet50")
    models: tuple[str, ...] = ()  # Named presets or smp:architecture:encoder
    ensemble: bool = False
    loss: str = "structural"  # structural | dice_bce | focal_tversky
    loss_weights: tuple[float, ...] = (1.0, 1.0, 0.35, 0.3, 0.15)
    focal_gamma: float = 2.0
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    validation_patches: int = 8
    candidate_mode: str = "full_frame"
    detector_model: str = "yolo26s.pt"
    detector_epochs: int = 20
    detector_image_size: int = 1280
    detector_confidence: float = 0.1
    candidate_padding: float = 0.25
    candidate_fallback: bool = True
    pretrained: bool = True
    cuda_amp: bool = True
    cudnn_enabled: bool = True
    cudnn_benchmark: bool = False
    cuda_engine_fallback: bool = True
    epochs: int = 20
    steps_per_epoch: int = 200
    tile_size: int = 768
    batch_size: int = 16
    accumulation: int = 2
    encoder_lr: float = 3e-5
    decoder_lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    early_stopping: bool = True
    patience: int = (
        3  # consecutive validation events without meaningful PQ improvement
    )
    min_delta: float = (
        1e-3  # absolute macro-PQ improvement that resets patience
    )
    val_every: int = 4
    checkpoint_val_images: int = 24
    # Versioned in run signatures: changing preprocessing requires retraining.
    preprocessing_version: str = "disk_contrast_v2"
    preprocessing: str = "clahe"  # legacy | robust | clahe
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8  # grid count, not tile width in pixels
    clahe_blend: float = 0.35
    positive_sampling: str = "instances"  # instances | pixels
    disk_crop_probability: float = 0.9
    positive_crop_probability: float = 0.65
    context_probability: float = 0.15
    embargo_days: int = 3
    overlap: int = 192
    inference_batch_size: int = 16
    tta_flips: bool = True
    workers: int = 0  # portable in notebooks, including macOS/Windows
    ema_decay: float = 0.995
    resume: bool = True
    run_training: bool = True
    run_submission: bool = True
    max_test_images: int | None = None

    def __post_init__(self):
        if self.profile not in {"competition", "balanced", "smoke"}:
            raise ValueError(f"Unknown profile: {self.profile}")
        if self.preprocessing not in {"legacy", "robust", "clahe"}:
            raise ValueError("preprocessing must be legacy, robust, or clahe")
        if self.positive_sampling not in {"instances", "pixels"}:
            raise ValueError("positive_sampling must be instances or pixels")
        if (
            not math.isfinite(self.clahe_clip_limit)
            or self.clahe_clip_limit <= 0
        ):
            raise ValueError("clahe_clip_limit must be finite and positive")
        if (
            not isinstance(self.clahe_grid_size, int)
            or self.clahe_grid_size < 1
        ):
            raise ValueError("clahe_grid_size must be a positive integer")
        if (
            not 0 <= self.clahe_blend <= 1
            or not 0 <= self.disk_crop_probability <= 1
        ):
            raise ValueError(
                "clahe_blend and disk_crop_probability must be in [0, 1]"
            )
        if self.model_architecture not in {
            CUSTOM_ARCHITECTURE,
            *(f"smp_{name}" for name in SMP_ARCHITECTURES),
        }:
            raise ValueError("Unsupported model architecture")
        if not self.encoders or (
            not self.models
            and self.model_architecture == CUSTOM_ARCHITECTURE
            and not set(self.encoders)
            <= {
                "resnet18",
                "resnet34",
                "resnet50",
            }
        ):
            raise ValueError("Choose resnet18, resnet34, or resnet50 encoders")
        if isinstance(self.models, str) or isinstance(self.encoders, str):
            raise ValueError(
                "models and encoders must be lists or tuples, not strings"
            )
        for model in self.models:
            resolve_model(model)
        if self.ensemble and len(self.models) < 2:
            raise ValueError("ensemble requires at least two selected models")
        if len(set(self.models)) != len(self.models):
            raise ValueError("models must not contain duplicates")
        if self.loss not in {"structural", "dice_bce", "focal_tversky"}:
            raise ValueError(
                "loss must be structural, dice_bce, or focal_tversky"
            )
        if (
            len(self.loss_weights) != 5
            or any(not math.isfinite(w) or w < 0 for w in self.loss_weights)
            or not any(self.loss_weights)
        ):
            raise ValueError(
                "loss_weights must contain five finite nonnegative values, with at least one positive"
            )
        for name in (
            "focal_gamma",
            "tversky_alpha",
            "tversky_beta",
            "candidate_padding",
        ):
            if (
                not math.isfinite(getattr(self, name))
                or getattr(self, name) < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.tversky_alpha + self.tversky_beta <= 0:
            raise ValueError("tversky_alpha + tversky_beta must be positive")
        if self.candidate_mode not in {"full_frame", "yolo"}:
            raise ValueError("candidate_mode must be full_frame or yolo")
        if not 0 < self.detector_confidence <= 1:
            raise ValueError("detector_confidence must be in (0, 1]")
        if self.detector_image_size < 32 or self.detector_image_size % 32:
            raise ValueError("detector_image_size must be divisible by 32")
        if self.epochs < 1 or self.val_every < 1 or self.patience < 1:
            raise ValueError(
                "epochs, val_every, and patience must be positive"
            )
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")
        if self.tile_size < 32 or self.tile_size % 32:
            raise ValueError("tile_size must be positive and divisible by 32")
        if not 0 <= self.overlap < self.tile_size:
            raise ValueError(
                "overlap must be smaller than tile_size and nonnegative"
            )
        if self.n_folds != 1 or tuple(self.folds) != (0,):
            raise ValueError(
                "Yearly splitting requires n_folds=1 and folds=(0,)"
            )
        yearly_windows(
            self.yearly_train_start,
            self.yearly_train_end,
            self.yearly_val_start,
            self.yearly_val_end,
        )
        if len(set(self.folds)) != len(self.folds) or len(
            set(self.encoders)
        ) != len(self.encoders):
            raise ValueError("folds and encoders must not contain duplicates")
        for name in (
            "steps_per_epoch",
            "batch_size",
            "accumulation",
            "inference_batch_size",
            "checkpoint_val_images",
            "validation_patches",
            "detector_epochs",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.workers < 0 or self.embargo_days < 0 or self.warmup_epochs < 0:
            raise ValueError(
                "workers, embargo_days and warmup_epochs must be nonnegative"
            )
        for name in (
            "positive_crop_probability",
            "context_probability",
            "ema_decay",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between zero and one")
        for name in ("encoder_lr", "decoder_lr", "weight_decay"):
            if (
                not math.isfinite(getattr(self, name))
                or getattr(self, name) < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.max_test_images is not None and self.max_test_images < 1:
            raise ValueError("max_test_images must be positive")
        if self.profile != "smoke" and self.max_test_images is not None:
            raise ValueError("Only smoke runs may limit test coverage")

    @classmethod
    def from_profile(cls, profile="competition", **overrides):
        """Create profile defaults, then apply explicit overrides.

        Parameters
        ----------
        profile : {"competition", "balanced", "smoke"}
            Compute budget and model ensemble preset.
        **overrides
            Config fields that take precedence over the preset.

        Returns
        -------
        Config
            Validated experiment configuration.
        """
        presets = {
            "competition": {},
            "balanced": dict(
                encoders=("resnet34",), tile_size=640, overlap=160, epochs=32
            ),
            "smoke": dict(
                folds=(0,),
                encoders=("resnet18",),
                pretrained=False,
                epochs=1,
                steps_per_epoch=2,
                tile_size=128,
                overlap=32,
                batch_size=16,
                accumulation=1,
                val_every=1,
                checkpoint_val_images=1,
                tta_flips=False,
                max_test_images=2,
            ),
        }
        if profile not in presets:
            raise ValueError(f"Unknown profile: {profile}")
        return cls(profile=profile, **(presets[profile] | overrides))

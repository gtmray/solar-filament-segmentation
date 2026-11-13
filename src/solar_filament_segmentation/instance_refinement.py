"""Instance-conditioned refinement of coarse masks using native image crops."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .config import Config
from .data.augmentation import (
    AUGMENTATION_RECIPES,
    augment_geometry,
    augment_intensity,
)
from .data.preprocessing import normalize_gray

if TYPE_CHECKING:
    import pandas as pd

    from .data.repository import FilamentRepository

Box = tuple[int, int, int, int]


class InstanceRefiner(nn.Module):
    """Predict one instance from grayscale intensity and its coarse mask."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        self.network = smp.Unet(
            encoder_name="resnet18",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
            decoder_channels=(128, 64, 32, 16, 16),
        )
        rgb_weight = self.network.encoder.conv1.weight.detach().clone()
        self.network.encoder.set_in_channels(2, pretrained=pretrained)
        if pretrained:
            with torch.no_grad():
                self.network.encoder.conv1.weight[:, :1].copy_(
                    rgb_weight.sum(dim=1, keepdim=True)
                )
                self.network.encoder.conv1.weight[:, 1:].zero_()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return full-resolution logits, padding arbitrary crop dimensions."""
        height, width = inputs.shape[-2:]
        padded = F.pad(inputs, (0, -width % 32, 0, -height % 32))
        return self.network(padded)[..., :height, :width]


def build_instance_refiner(pretrained: bool = True) -> nn.Module:
    """Build a two-channel grayscale and guidance-mask U-Net.

    Parameters
    ----------
    pretrained : bool, optional
        Initialize ResNet-18 from ImageNet. Its RGB stem weights are summed
        into the grayscale channel; the mask channel starts at zero.

    Returns
    -------
    torch.nn.Module
        Network accepting ``(B, 2, H, W)`` and returning ``(B, 1, H, W)``.
    """
    return InstanceRefiner(pretrained)


def _square_box(
    box: Box, crop_size: int, padding: float, jitter: bool = False
) -> Box:
    x0, y0, x1, y1 = box
    side = max(crop_size, math.ceil(max(x1 - x0, y1 - y0) * (1 + padding * 2)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if jitter:
        cx += random.uniform(-0.06, 0.06) * side
        cy += random.uniform(-0.06, 0.06) * side
    left, top = math.floor(cx - side / 2), math.floor(cy - side / 2)
    return left, top, left + side, top + side


def _extract(image: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    height, width = image.shape
    result = np.zeros((y1 - y0, x1 - x0), dtype=image.dtype)
    sx0, sy0, sx1, sy1 = (
        max(0, x0),
        max(0, y0),
        min(width, x1),
        min(height, y1),
    )
    if sx0 < sx1 and sy0 < sy1:
        result[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[
            sy0:sy1, sx0:sx1
        ]
    return result


def _degrade_mask(target: np.ndarray, resolution: int = 28) -> np.ndarray:
    height, width = target.shape
    coarse = cv2.resize(
        cv2.resize(
            target, (resolution, resolution), interpolation=cv2.INTER_AREA
        ),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    if 0 < coarse.max() < 0.25:
        coarse *= 0.5 / coarse.max()
    reference = coarse.copy()
    if random.random() < 0.7:
        radius = random.choice((1, 2, 3))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2
        )
        operation = cv2.dilate if random.random() < 0.5 else cv2.erode
        coarse = operation(coarse, kernel)
    if random.random() < 0.7:
        shift = max(1, round(min(height, width) * 0.025))
        transform = np.array(
            [
                [1, 0, random.randint(-shift, shift)],
                [0, 1, random.randint(-shift, shift)],
            ],
            dtype=np.float32,
        )
        coarse = cv2.warpAffine(coarse, transform, (width, height))
    if random.random() < 0.25:
        ys, xs = np.nonzero(coarse > 0.2)
        if len(xs):
            chosen = random.randrange(len(xs))
            radius = random.randint(2, max(3, min(height, width) // 24))
            y, x = int(ys[chosen]), int(xs[chosen])
            coarse[
                max(0, y - radius) : y + radius,
                max(0, x - radius) : x + radius,
            ] *= 0.2
    if coarse.max() < 0.1 or coarse.sum() < reference.sum() * 0.05:
        coarse = reference
    if random.random() < 0.5:
        coarse += np.random.normal(0, 0.025, coarse.shape).astype(np.float32)
    return np.clip(coarse, 0, 1)


def make_refinement_sample(
    normalized_image: np.ndarray,
    instance_mask: np.ndarray,
    crop_size: int = 384,
    *,
    augment: bool = True,
    augmentation: str = "basic",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one selected instance while retaining neighboring background.

    Parameters
    ----------
    normalized_image : numpy.ndarray
        Full observation normalized to ``[0, 1]`` before cropping.
    instance_mask : numpy.ndarray
        One instance's mask. Neighboring objects must not be unioned into it.
    crop_size : int, optional
        Network crop width and height. Small instances retain native scale.
    augment : bool, optional
        Jitter geometry, intensities, and synthetic coarse-mask guidance.
    augmentation : {"basic", "solar_v1"}, optional
        Training recipe. Solar guidance mixes 28-, 40-, and 56-pixel masks to
        cover coarse errors and the detector's native 56-pixel ROI resolution.

    Returns
    -------
    tuple of torch.Tensor
        Two-channel input and one-channel target tensors.
    """
    if augmentation not in AUGMENTATION_RECIPES:
        raise ValueError(f"Unknown augmentation recipe: {augmentation}")
    yy, xx = np.nonzero(instance_mask)
    if not len(xx):
        raise ValueError("Refinement requires a nonempty instance mask")
    bounds = (
        int(xx.min()),
        int(yy.min()),
        int(xx.max()) + 1,
        int(yy.max()) + 1,
    )
    padding = random.uniform(0.15, 0.4) if augment else 0.25
    box = _square_box(bounds, crop_size, padding, jitter=augment)
    image = cv2.resize(_extract(normalized_image, box), (crop_size,) * 2)
    target = cv2.resize(
        _extract(instance_mask.astype(np.uint8), box),
        (crop_size,) * 2,
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    if augment and augmentation == "solar_v1":
        image, masks = augment_geometry(image, [target])
        target = masks[0].astype(np.float32)
        image = augment_intensity(image)
    elif augment:
        rotation = random.randrange(4)
        image, target = np.rot90(image, rotation), np.rot90(target, rotation)
        if random.random() < 0.5:
            image, target = np.fliplr(image), np.fliplr(target)
        image = np.clip(
            image * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05),
            0,
            1,
        )
        image = image ** random.uniform(0.85, 1.15)
        if random.random() < 0.2:
            image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.2, 0.8))
    coarse = (
        _degrade_mask(
            np.ascontiguousarray(target),
            random.choice((28, 40, 56)) if augmentation == "solar_v1" else 28,
        )
        if augment
        else target.copy()
    )
    inputs = np.stack([(image - 0.5) / 0.25, coarse]).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(inputs)), torch.from_numpy(
        np.ascontiguousarray(target[None])
    )


class InstanceRefinementDataset(Dataset):
    """Sample observations, independent experts, and instances uniformly."""

    def __init__(
        self,
        frame: pd.DataFrame,
        repository: FilamentRepository,
        crop_size: int = 384,
        samples: int = 1000,
        preprocessing_config: object | None = None,
        augmentation: str = "basic",
    ) -> None:
        if augmentation not in AUGMENTATION_RECIPES:
            raise ValueError(f"Unknown augmentation recipe: {augmentation}")
        self.augmentation = augmentation
        if crop_size < 32 or crop_size % 32:
            raise ValueError("crop_size must be positive and divisible by 32")
        if samples < 1:
            raise ValueError("samples must be positive")
        self.groups = list(
            frame.groupby("filename").image_id.apply(list).items()
        )
        if not self.groups:
            raise ValueError("Refinement training data is empty")
        self.repository = repository
        self.crop_size, self.samples = crop_size, samples
        self.preprocessing_config = preprocessing_config or Config()

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        del index
        for _ in range(32):
            filename, image_ids = random.choice(self.groups)
            masks = self.repository.masks(random.choice(image_ids))
            if masks:
                image = normalize_gray(
                    self.repository.image(filename), self.preprocessing_config
                )
                return make_refinement_sample(
                    image,
                    random.choice(masks),
                    self.crop_size,
                    augmentation=self.augmentation,
                )
        raise ValueError("Could not sample a nonempty refinement instance")


def refinement_loss(
    logits: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Combine pixelwise BCE and per-instance soft Dice loss."""
    logits, target = logits.float(), target.float()
    probability = logits.sigmoid()
    axes = tuple(range(1, target.ndim))
    dice = (2 * (probability * target).sum(axes) + 1) / (
        probability.sum(axes) + target.sum(axes) + 1
    )
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


@torch.inference_mode()
def refine_instances(
    model: nn.Module,
    raw_image: np.ndarray,
    candidates: list[dict[str, Any]],
    device: torch.device | str,
    crop_size: int = 384,
    preprocessing_config: object | None = None,
) -> list[dict[str, Any]]:
    """Refine local masks while preserving each detector instance's identity.

    Parameters
    ----------
    model : torch.nn.Module
        Instance-conditioned refiner already loaded on ``device``.
    raw_image : numpy.ndarray
        Native grayscale observation.
    candidates : list of dict
        Each record contains a native exclusive ``box=(x0,y0,x1,y1)``, a
        local float ``mask`` matching that box, and a detector ``score``.
    device : torch.device or str
        Inference device.
    crop_size : int, optional
        Fixed network input size. Large ROIs are resized to fit; smaller ROIs
        retain native scale with padding.
    preprocessing_config : object, optional
        Full-observation normalization settings; defaults to ``Config()``.

    Returns
    -------
    list of dict
        Records with refined native probabilities and their context boxes.
        Disconnected regions retain one instance ID; no component splitting
        or score filtering occurs here.
    """
    if crop_size < 32 or crop_size % 32:
        raise ValueError("crop_size must be positive and divisible by 32")
    if not candidates:
        return []
    model.eval()
    image = normalize_gray(raw_image, preprocessing_config or Config())
    height, width = image.shape
    refined = []
    for candidate in candidates:
        source_box = tuple(int(value) for value in candidate["box"])
        x0, y0, x1, y1 = source_box
        coarse = np.asarray(candidate["mask"], dtype=np.float32)
        if (
            not 0 <= x0 < x1 <= width
            or not 0 <= y0 < y1 <= height
            or coarse.shape != (y1 - y0, x1 - x0)
        ):
            raise ValueError("Candidate mask and native box geometry disagree")
        crop_box = _square_box(source_box, crop_size, 0.25)
        left, top, right, bottom = crop_box
        guide = np.zeros((bottom - top, right - left), dtype=np.float32)
        guide[y0 - top : y1 - top, x0 - left : x1 - left] = coarse
        patch = cv2.resize(_extract(image, crop_box), (crop_size,) * 2)
        guide = cv2.resize(guide, (crop_size,) * 2)
        inputs = torch.from_numpy(
            np.stack([(patch - 0.5) / 0.25, guide]).astype(np.float32)
        )[None].to(device)
        probability = model(inputs).float().sigmoid()[0, 0].cpu().numpy()
        probability = cv2.resize(probability, (right - left, bottom - top))
        clipped_box = (
            max(0, left),
            max(0, top),
            min(width, right),
            min(height, bottom),
        )
        cx0, cy0, cx1, cy1 = clipped_box
        refined.append(
            {
                **candidate,
                "box": clipped_box,
                "mask": np.ascontiguousarray(
                    probability[cy0 - top : cy1 - top, cx0 - left : cx1 - left]
                ),
            }
        )
    return refined

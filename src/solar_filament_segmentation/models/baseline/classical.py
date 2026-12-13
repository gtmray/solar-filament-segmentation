"""Dark-filament detectors with a common ``predict(image)`` interface.

Inputs are finite 2-D grayscale arrays: uint8, or floats in [0, 1]. Outputs
are int32 instance maps of the same shape (zero background). No fit step,
downloads, GPU, labels, or persistent learned state are used. Clustering is
performed independently on each input image.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class BaselineConfig:
    """Spatial settings refer to a 2048-pixel image and scale with resolution."""

    background_sigma: float = 24.0
    blackhat_size: int = 65
    min_area: int = 160
    smoothing_sigma: float = 1.2
    min_length: float = 32.0
    min_elongation: float = 2.0
    limb_margin: float = 0.015
    min_contrast: float = 0.08
    clusters: int = 3

    def __post_init__(self):
        if not np.isfinite(self.smoothing_sigma) or self.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be nonnegative and finite")
        if not np.isfinite(self.min_length) or self.min_length < 0:
            raise ValueError("min_length must be nonnegative and finite")
        if not np.isfinite(self.min_elongation) or self.min_elongation < 1:
            raise ValueError("min_elongation must be finite and >= 1")
        if (
            not np.isfinite(self.background_sigma)
            or self.background_sigma <= 0
        ):
            raise ValueError("background_sigma must be positive and finite")
        if self.blackhat_size < 3 or self.blackhat_size % 2 != 1:
            raise ValueError("blackhat_size must be odd and >= 3")
        if self.min_area < 1 or not 0 <= self.limb_margin < 0.5:
            raise ValueError(
                "min_area must be >= 1 and limb_margin in [0, .5)"
            )
        if not 0 <= self.min_contrast <= 1 or not 2 <= self.clusters <= 8:
            raise ValueError(
                "min_contrast must be in [0, 1], clusters in [2, 8]"
            )


def _prepare(image, config):
    image = np.asarray(image)
    if image.ndim != 2 or min(image.shape) < 8:
        raise ValueError("Expected a 2-D grayscale image at least 8 x 8")
    if image.dtype == np.uint8:
        gray = image.astype(np.float32) / 255
    elif np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Float images must be finite and in [0, 1]")
        gray = image.astype(np.float32)
    else:
        raise ValueError("Use uint8 or floating-point grayscale images")
    scale = min(gray.shape) / 2048
    if np.ptp(gray) < 1e-6:
        return gray, np.zeros(gray.shape, bool), np.zeros_like(gray), scale
    byte = np.rint(gray * 255).astype(np.uint8)
    _, bright = cv2.threshold(
        byte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    if count <= 1:
        return gray, np.zeros(gray.shape, bool), np.zeros_like(gray), scale
    disk = ndi.binary_fill_holes(
        labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    )
    distance = cv2.distanceTransform(disk.astype(np.uint8), cv2.DIST_L2, 5)
    disk &= distance > max(1, config.limb_margin * min(gray.shape))
    if config.smoothing_sigma:
        gray = cv2.GaussianBlur(
            gray, (0, 0), max(0.3, config.smoothing_sigma * scale)
        )
    # Mask-normalized smoothing avoids pulling the black sky into the background.
    sigma = max(1.0, config.background_sigma * scale)
    weight = cv2.GaussianBlur(disk.astype(np.float32), (0, 0), sigma)
    background = cv2.GaussianBlur(gray * disk, (0, 0), sigma) / np.maximum(
        weight, 1e-6
    )
    contrast = np.clip(
        (background - gray) / np.maximum(background, 1e-6), 0, 1
    )
    contrast[~disk] = 0
    return gray, disk, contrast, scale


def _otsu(values, disk, floor):
    samples = np.rint(np.clip(values[disk], 0, 1) * 255).astype(np.uint8)
    if not samples.size or np.ptp(samples) == 0:
        return np.zeros_like(disk)
    threshold, _ = cv2.threshold(
        samples, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return disk & (values > max(floor, threshold / 255))


def _instances(mask, config, scale, disk):
    # Avoid opening thin filaments; close only small gaps, then reject tiny noise.
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    mask[~disk] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(count, np.int32)
    candidates = (
        np.flatnonzero(
            stats[1:, cv2.CC_STAT_AREA]
            >= max(3, round(config.min_area * scale**2))
        )
        + 1
    )
    next_id = 1
    for label in candidates:
        x, y, width, height, _ = stats[label]
        component = (labels[y : y + height, x : x + width] == label).astype(
            np.uint8
        )
        moments = cv2.moments(component, binaryImage=True)
        area = moments["m00"]
        covariance = (
            np.array(
                [
                    [moments["mu20"], moments["mu11"]],
                    [moments["mu11"], moments["mu02"]],
                ]
            )
            / area
        )
        minor, major = np.maximum(np.linalg.eigvalsh(covariance), 0)
        length = 4 * np.sqrt(major)
        elongation = np.sqrt(major / max(minor, 1e-6))
        if (
            length < config.min_length * scale
            or elongation < config.min_elongation
        ):
            continue
        keep[label] = next_id
        next_id += 1
    return keep[labels]


class LocalContrastBaseline:
    """Otsu threshold of relative darkness against a local smooth background."""

    name = "local_contrast"

    def __init__(self, config=None):
        self.config = config or BaselineConfig()

    def _mask(self, _gray, disk, contrast, _scale):
        return _otsu(contrast, disk, self.config.min_contrast)

    def predict(self, image):
        gray, disk, contrast, scale = _prepare(image, self.config)
        mask = self._mask(gray, disk, contrast, scale)
        return _instances(mask, self.config, scale, disk)


class BlackHatBaseline(LocalContrastBaseline):
    """Morphological closing minus intensity emphasizes narrow dark structures."""

    name = "blackhat"

    def _mask(self, gray, disk, contrast, scale):
        size = max(3, round(self.config.blackhat_size * scale) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        return _otsu(response, disk, self.config.min_contrast) & (
            contrast > self.config.min_contrast / 2
        )


class KMeansBaseline(LocalContrastBaseline):
    """Deterministic, histogram-weighted 1-D k-means on local contrast.

    Lloyd updates fit only the current image's 256-bin contrast histogram.
    The darkest cluster (highest contrast) supplies the foreground. This is
    unsupervised per-image fitting, not a pretrained or dataset-trained model.
    """

    name = "kmeans"

    def _mask(self, _gray, disk, contrast, _scale):
        if not disk.any():
            return disk
        bins = np.rint(contrast * 255).astype(np.uint8)
        counts = np.bincount(bins[disk], minlength=256)
        occupied = np.flatnonzero(counts)
        if len(occupied) < self.config.clusters:
            return _otsu(contrast, disk, self.config.min_contrast)
        centers = np.linspace(occupied[0], occupied[-1], self.config.clusters)
        values = np.arange(256)
        for _ in range(50):
            assignments = np.abs(values[:, None] - centers).argmin(axis=1)
            updated = centers.copy()
            for index in range(len(centers)):
                weights = counts * (assignments == index)
                if weights.sum():
                    updated[index] = np.average(values, weights=weights)
            if np.allclose(updated, centers, atol=1e-5):
                break
            centers = updated
        assignments = np.abs(values[:, None] - centers).argmin(axis=1)
        return (
            disk
            & (assignments[bins] == centers.argmax())
            & (contrast > self.config.min_contrast)
        )


def make_baselines(config=None):
    """Return fresh named detectors with shared, explicit hyperparameters."""
    return {
        model.name: model(config)
        for model in (LocalContrastBaseline, BlackHatBaseline, KMeansBaseline)
    }

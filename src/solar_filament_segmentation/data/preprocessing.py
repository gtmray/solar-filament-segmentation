"""Grayscale normalization and mask-derived three-head supervision."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def solar_support(image):
    """Estimate the illuminated disk, filling dark structures inside its outline.

    This is an image-only sampling/statistics mask, never an annotation target.
    No circular fit, limb erosion, or resizing is applied to the model input.
    """
    candidate = (image > 10).astype(np.uint8)
    contours, _ = cv2.findContours(
        candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.zeros(image.shape, dtype=bool)
    largest = max(contours, key=cv2.contourArea)
    support = np.zeros_like(candidate)
    cv2.drawContours(support, [largest], -1, 1, thickness=cv2.FILLED)
    return support.astype(bool)


def normalize_gray(image, config=None):
    """Normalize a full observation before any crops or inference tiles.

    ``legacy`` reproduces the previous percentile stretch. ``robust`` centers
    disk intensities at their median using the P5-P95 span. ``clahe`` blends
    that image with contrast-limited adaptive histogram equalization. Geometry
    and one-channel inputs are preserved; no mask morphology or denoising occurs.
    With no config, retain the legacy behavior for existing callers/checkpoints.
    """
    mode = getattr(config, "preprocessing", "legacy")
    values = image.astype(np.float32)
    if mode == "legacy":
        solar_pixels = image[image > 10]
        if solar_pixels.size == 0:
            return values / 255.0
        lo, hi = map(float, np.percentile(solar_pixels, [0.5, 99.5]))
        return np.clip((values - lo) / max(hi - lo, 1.0), 0, 1).astype(
            np.float32
        )
    if mode not in {"robust", "clahe"}:
        raise ValueError(f"Unknown preprocessing mode: {mode}")
    support = solar_support(image)
    if not support.any():
        return np.zeros(image.shape, dtype=np.float32)
    lo, center, hi = np.percentile(values[support], [5, 50, 95])
    # Leave headroom for dark filaments and bright active regions. The floor
    # avoids amplifying quantization/noise in near-constant observations.
    # Smooth compression retains intensity differences in the dark limb and
    # bright regions instead of clipping either tail to a constant value.
    normalized = (
        0.5
        + np.arctan(3.0 * (values - center) / max(float(hi - lo), 8.0)) / np.pi
    )
    if mode == "clahe":
        enhanced = (
            cv2.createCLAHE(
                clipLimit=getattr(config, "clahe_clip_limit", 2.0),
                tileGridSize=(getattr(config, "clahe_grid_size", 8),) * 2,
            )
            .apply(np.rint(normalized * 255).astype(np.uint8))
            .astype(np.float32)
            / 255.0
        )
        blend = getattr(config, "clahe_blend", 0.35)
        normalized = (1 - blend) * normalized + blend * enhanced
    normalized[~support] = 0
    return normalized.astype(np.float32)


def instance_targets(labels, distance_cap=16.0):
    """Derive foreground, instance boundary, and interior-distance targets.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer instance map, zero for background.
    distance_cap : float
        Interior distance in pixels corresponding to a target of one.

    Returns
    -------
    numpy.ndarray
        Float32 array of shape (3, height, width).
    """
    foreground = labels > 0
    boundary = (
        find_boundaries(labels, connectivity=2, mode="inner") & foreground
    )
    distance = np.zeros(labels.shape, dtype=np.float32)
    # Measure each object separately: touching instances retain a separating ridge.
    for instance_id, region in enumerate(ndi.find_objects(labels), 1):
        if region is None:
            continue
        obj = labels[region] == instance_id
        padded = np.pad(obj, 1)
        d = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
        distance[region] = np.maximum(
            distance[region], np.minimum(d / distance_cap, 1) * obj
        )
    return np.stack([foreground, boundary, distance]).astype(np.float32)

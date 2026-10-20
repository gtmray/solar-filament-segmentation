"""Grayscale normalization and mask-derived three-head supervision."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def normalize_gray(image):
    """Robustly scale grayscale intensities without manufacturing RGB channels.

    Parameters
    ----------
    image : numpy.ndarray
        Full grayscale observation, dtype uint8.

    Returns
    -------
    numpy.ndarray
        Float32 image approximately in [0, 1], with original geometry.
    """
    solar_pixels = image[image > 10]
    if solar_pixels.size == 0:
        return image.astype(np.float32) / 255.0
    lo, hi = map(float, np.percentile(solar_pixels, [0.5, 99.5]))
    return np.clip(
        (image.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1
    ).astype(np.float32)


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

"""Paired grayscale augmentations that preserve independent instance masks."""

from __future__ import annotations

import random
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

AUGMENTATION_RECIPES = ("basic", "solar_v1")


def augment_geometry(
    image: NDArray[np.float32], masks: Sequence[NDArray]
) -> tuple[NDArray[np.float32], list[NDArray[np.uint8]]]:
    """Apply shared flips, quarter turns, and a mild affine transformation.

    Parameters
    ----------
    image : numpy.ndarray
        Two-dimensional normalized grayscale image.
    masks : sequence of numpy.ndarray
        Independent binary masks matching the image; overlaps are retained.

    Returns
    -------
    image : numpy.ndarray
        Contiguous float32 image, interpolated linearly for affine transforms.
    masks : list of numpy.ndarray
        Contiguous binary uint8 masks, interpolated with nearest neighbors.
        Reject the affine step if it removes more than half of any instance.
    """
    turns, reflected = random.randrange(4), random.random() < 0.5

    def orient(array: NDArray) -> NDArray:
        result = np.rot90(array, turns)
        return np.fliplr(result) if reflected else result

    image = np.array(orient(image), dtype=np.float32, order="C", copy=True)
    transformed = [
        np.array(orient(mask) != 0, dtype=np.uint8, order="C", copy=True)
        for mask in masks
    ]
    if random.random() < 0.5:
        height, width = image.shape
        matrix = cv2.getRotationMatrix2D(
            ((width - 1) / 2, (height - 1) / 2),
            random.uniform(-15, 15),
            random.uniform(0.95, 1.05),
        )
        matrix[:, 2] += (
            random.uniform(-0.02, 0.02) * width,
            random.uniform(-0.02, 0.02) * height,
        )
        warped = [
            cv2.warpAffine(
                mask,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for mask in transformed
        ]
        if all(
            after.sum() >= 0.5 * before.sum()
            for before, after in zip(transformed, warped, strict=True)
        ):
            image = cv2.warpAffine(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            transformed = warped
    return image, transformed


def augment_intensity(image: NDArray[np.float32]) -> NDArray[np.float32]:
    """Vary exposure, smooth illumination, seeing blur, and sensor noise.

    Parameters
    ----------
    image : numpy.ndarray
        Normalized grayscale image in [0, 1]. Exact-zero background and crop
        padding remain zero. No labels or guidance masks are modified.

    Returns
    -------
    numpy.ndarray
        Contiguous float32 image in [0, 1], without modifying the input.
    """
    background = image == 0
    image = image.astype(np.float32, copy=True)
    if random.random() < 0.8:
        image = np.clip(
            image * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05),
            0,
            1,
        ) ** random.uniform(0.85, 1.15)
    if random.random() < 0.3:
        height, width = image.shape
        x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
        image *= (
            1 + random.uniform(-0.1, 0.1) * x + random.uniform(-0.1, 0.1) * y
        )
    if random.random() < 0.2:
        image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.2, 0.7))
    if random.random() < 0.25:
        image += np.random.normal(
            0, random.uniform(0.002, 0.012), image.shape
        ).astype(np.float32)
    image[background] = 0
    return np.ascontiguousarray(np.clip(image, 0, 1), dtype=np.float32)

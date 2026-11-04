"""Native-resolution instance reconstruction and COCO mask encoding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pycocotools import mask as mask_utils
from scipy import ndimage as ndi
from skimage.segmentation import watershed


@dataclass(frozen=True)
class PostprocessConfig:
    """Specify foreground acceptance and instance separation in native pixels."""

    threshold: float = 0.45
    min_area: int = 80
    min_confidence: float = 0.5
    closing_radius: int = 0
    method: str = "components"
    seed_threshold: float = 0.65
    boundary_threshold: float = 0.5
    distance_threshold: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "threshold",
            "min_confidence",
            "seed_threshold",
            "boundary_threshold",
            "distance_threshold",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{name} must be finite and between zero and one"
                )
        if self.min_area < 1 or self.closing_radius < 0:
            raise ValueError(
                "min_area must be positive and closing_radius nonnegative"
            )
        if self.method not in {"components", "watershed", "hysteresis"}:
            raise ValueError(
                "method must be components, watershed, or hysteresis"
            )
        if (
            self.method == "hysteresis"
            and self.seed_threshold < self.threshold
        ):
            raise ValueError("hysteresis seed_threshold must be >= threshold")


def reconstruct_instances(
    probabilities: np.ndarray, params: PostprocessConfig
) -> np.ndarray:
    """Convert three probability maps into disjoint, individually scored masks.

    Parameters
    ----------
    probabilities : numpy.ndarray
        Foreground, boundary, and interior distance, shape (3, H, W).
    params : PostprocessConfig
        Thresholds selected using OOF validation only.

    Returns
    -------
    numpy.ndarray
        Int32 instance label image. Zero indicates background.
    """
    foreground, boundary, distance = probabilities
    binary = foreground >= params.threshold
    if params.closing_radius:
        radius = params.closing_radius
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        binary = ndi.binary_closing(
            binary, structure=xx * xx + yy * yy <= radius * radius
        )
    components = ndi.label(binary, structure=np.ones((3, 3)))[0]
    if params.method == "watershed":
        cores = (
            binary
            & (foreground >= params.seed_threshold)
            & (boundary < params.boundary_threshold)
            & (distance >= params.distance_threshold)
        )
        cores = ndi.binary_opening(cores, structure=np.ones((3, 3)))
        markers, marker_count = ndi.label(cores)
        # Every foreground component needs at least one seed, including thin masks.
        seeded_components = set(np.unique(components[markers > 0]))
        for component_id, region in enumerate(ndi.find_objects(components), 1):
            if region is None or component_id in seeded_components:
                continue
            region_mask = components[region] == component_id
            local_score = np.where(region_mask, foreground[region], -1)
            position = np.unravel_index(
                local_score.argmax(), local_score.shape
            )
            marker_count += 1
            markers[region][position] = marker_count
        components = watershed(
            0.6 * boundary - 0.4 * distance, markers, mask=binary
        ).astype(np.int32)
    elif params.method == "hysteresis":
        seeded = np.unique(components[foreground >= params.seed_threshold])
        seeded = seeded[seeded > 0]
        components = np.where(np.isin(components, seeded), components, 0)
    elif params.method != "components":
        raise ValueError(params.method)
    # Remove low-quality objects independently; avoid giant mask stacks in memory.
    result, new_id = np.zeros(binary.shape, np.int32), 0
    for component_id, region in enumerate(ndi.find_objects(components), 1):
        if region is None:
            continue
        instance = components[region] == component_id
        if (
            instance.sum() < params.min_area
            or foreground[region][instance].mean() < params.min_confidence
        ):
            continue
        new_id += 1
        result[region][instance] = new_id
    return result


def labels_to_rles(labels: np.ndarray) -> list[dict]:
    """Encode each nonempty instance with COCO's column-major compressed RLE."""
    rles = []
    for instance_id in np.unique(labels):
        if instance_id:
            rles.append(
                mask_utils.encode(
                    np.asfortranarray(labels == instance_id, dtype=np.uint8)
                )
            )
    return rles

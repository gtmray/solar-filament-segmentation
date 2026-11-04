"""Filter instance candidates without splitting them into connected components."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from .metrics import ground_truth_rles, instance_metrics
from .submission import EmptySubmissionError
from .submission_repair import validate_submission

INSTANCE_POSTPROCESSING_VERSION = "disjoint-v1"


@dataclass(frozen=True)
class InstanceSelection:
    """Specify validation-selected confidence, mask, and duplicate thresholds."""

    score_threshold: float = 0.3
    mask_threshold: float = 0.5
    min_area: int = 80
    nms_iou: float = 0.5
    use_refiner: bool = False

    def __post_init__(self) -> None:
        for key in ("score_threshold", "mask_threshold", "nms_iou"):
            if (
                not math.isfinite(getattr(self, key))
                or not 0 < getattr(self, key) < 1
            ):
                raise ValueError(f"{key} must be finite and in (0, 1)")
        if self.min_area < 1:
            raise ValueError("min_area must be positive")


def candidate_rles(
    candidates: list[dict],
    shape: tuple[int, int],
    params: InstanceSelection,
) -> list[dict]:
    """Keep disconnected parts of one detected filament under one instance ID.

    Parameters
    ----------
    candidates : list of dict
        Local ``mask`` probabilities, native ``box`` bounds, and detector ``score``.
    shape : tuple of int
        Original observation height and width.
    params : InstanceSelection
        Validation-selected acceptance and mask-IoU suppression settings.

    Returns
    -------
    list of dict
        Disjoint COCO RLEs. Higher-confidence detections own shared pixels;
        disconnected pieces retain one instance ID.
    """
    kept: list[dict] = []
    accepted: list[dict] = []
    occupied = np.zeros(shape, dtype=bool)
    for candidate in sorted(
        candidates, key=lambda item: item["score"], reverse=True
    ):
        if not math.isfinite(candidate["score"]):
            raise ValueError("Nonfinite detector score")
        if candidate["score"] < params.score_threshold:
            continue
        x0, y0, x1, y1 = map(int, candidate["box"])
        local = np.asarray(candidate["mask"])
        if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError("Candidate box is outside the native image")
        if local.shape != (y1 - y0, x1 - x0) or not np.isfinite(local).all():
            raise ValueError("Invalid local candidate mask")
        binary = local >= params.mask_threshold
        if binary.sum() < params.min_area:
            continue
        full_mask = np.zeros(shape, dtype=np.uint8, order="F")
        full_mask[y0:y1, x0:x1] = binary
        rle = mask_utils.encode(full_mask)
        if accepted and np.any(
            mask_utils.iou([rle], accepted, [0] * len(accepted))
            > params.nms_iou
        ):
            continue
        available = ~occupied[y0:y1, x0:x1]
        binary = binary & available
        if binary.sum() < params.min_area:
            continue
        accepted.append(rle)
        full_mask[y0:y1, x0:x1] = binary
        kept.append(mask_utils.encode(full_mask))
        occupied[y0:y1, x0:x1] |= binary
    return kept


def score_instances(
    repository,
    filename: str,
    candidates: list[dict],
    params: InstanceSelection,
) -> list[dict]:
    """Score every independent expert without discarding annotation overlaps."""
    shape = repository.image(filename).shape
    predicted = candidate_rles(candidates, shape, params)
    return [
        {
            "filename": filename,
            "image_id": image_id,
            **instance_metrics(
                predicted, ground_truth_rles(repository, image_id)
            ),
        }
        for image_id in repository.by_file[filename]
    ]


def save_candidates(path: Path, candidates: list[dict]) -> None:
    """Store local probabilities without pickle or native full-frame mask stacks."""
    arrays = {
        "boxes": np.asarray(
            [c["box"] for c in candidates], dtype=np.int32
        ).reshape(-1, 4),
        "scores": np.asarray(
            [c["score"] for c in candidates], dtype=np.float32
        ),
        **{
            f"mask_{i}": np.asarray(c["mask"], dtype=np.float32)
            for i, c in enumerate(candidates)
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_candidates(path: Path) -> list[dict]:
    """Read the portable local candidate cache."""
    with np.load(path, allow_pickle=False) as arrays:
        return [
            {
                "box": tuple(map(int, box)),
                "score": float(score),
                "mask": arrays[f"mask_{i}"].astype(np.float32),
            }
            for i, (box, score) in enumerate(
                zip(arrays["boxes"], arrays["scores"], strict=True)
            )
        ]


def export_instances(
    predictions, output: Path, *, allow_empty: bool = False
) -> pd.DataFrame:
    """Atomically write native RLEs and verify their orientation and identifiers."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.csv")
    audit, seen = [], set()
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filament_id", "segmentation_rle"])
        for filename, shape, rles in predictions:
            if tuple(shape) != (2048, 2048):
                raise ValueError(
                    "Competition output must have native 2048 x 2048 geometry"
                )
            if filename in seen:
                raise ValueError("Duplicate observation in export")
            seen.add(filename)
            for index, rle in enumerate(rles, 1):
                decoded = mask_utils.decode(rle)
                counts = rle["counts"].decode("ascii")
                if (
                    decoded.shape != shape
                    or not decoded.any()
                    or any(c in counts for c in "\"'")
                ):
                    raise ValueError("Invalid competition RLE")
                restored = mask_utils.decode(
                    {"size": list(shape), "counts": counts.encode("ascii")}
                )
                if not np.array_equal(decoded, restored):
                    raise ValueError(
                        "RLE round trip changed the instance mask"
                    )
                writer.writerow([f"{Path(filename).stem}_{index}", counts])
            audit.append(
                {"filename": filename, "predicted_instances": len(rles)}
            )
    if (
        not any(row["predicted_instances"] for row in audit)
        and not allow_empty
    ):
        temporary.unlink()
        raise EmptySubmissionError(
            "No filament detections; inspect validation before submitting"
        )
    try:
        validate_submission(temporary, allow_empty=allow_empty)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    table = pd.DataFrame(audit)
    table.to_csv(output.with_name(f"{output.stem}_audit.csv"), index=False)
    return table

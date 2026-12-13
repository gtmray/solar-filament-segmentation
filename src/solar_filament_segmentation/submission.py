"""Atomic competition CSV export with native-resolution RLE verification."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from tqdm import tqdm

from .postprocessing import labels_to_rles, reconstruct_instances


class EmptySubmissionError(RuntimeError):
    """A real submission must contain at least one predicted filament."""


def write_submission(
    probability_paths, params, output_path, *, allow_empty=False
):
    """Write and verify a competition-format CSV from native-resolution maps.

    Parameters
    ----------
    probability_paths : dict
        Image filename to cached three-channel probability map.
    params : PostprocessConfig
        Locked validation-selected reconstruction settings.
    output_path : pathlib.Path
        Destination CSV. A temporary file is atomically renamed after validation.
    allow_empty : bool, optional
        Permit a header-only CSV for smoke checks. Real submissions reject it.

    Returns
    -------
    pandas.DataFrame
        Per-image audit including predicted instance counts.
    """
    predictions = (
        (filename, np.load(path))
        for filename, path in sorted(probability_paths.items())
    )
    return write_prediction_submission(
        predictions, params, output_path, allow_empty=allow_empty
    )


def write_prediction_submission(
    predictions, params, output_path, *, allow_empty=False
):
    """Stream (filename, probability array) pairs through the verified CSV writer.

    Consume each native-resolution prediction once, without requiring a disk
    cache or retaining the full test set in memory. The CSV format, atomic
    replacement, RLE validation, and empty-output policy match write_submission.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.csv")
    audit, seen_ids = [], set()
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["filament_id", "segmentation_rle"]
        )
        writer.writeheader()
        for filename, probabilities in tqdm(
            predictions, desc="Encode and validate CSV"
        ):
            p = probabilities.astype(np.float32, copy=False)
            if not (p.shape == (3, 2048, 2048)):
                raise ValueError(
                    "Submission probabilities must have shape (3, 2048, 2048)"
                )
            if not np.isfinite(p).all():
                raise ValueError(
                    f"Nonfinite submission probabilities: {filename}"
                )
            labels = reconstruct_instances(p, params)
            count = 0
            for count, rle in enumerate(labels_to_rles(labels), 1):
                filament_id = f"{Path(filename).stem}_{count}"
                counts = rle["counts"].decode("ascii")
                if not (filament_id not in seen_ids and counts):
                    raise ValueError(
                        "Duplicate filament identifier or empty compressed RLE"
                    )
                if not ('"' not in counts and "'" not in counts):
                    raise ValueError(
                        "Compressed RLE must not contain quotation marks"
                    )
                # Check exact orientation/bytes before placing anything in the CSV.
                decoded = mask_utils.decode(
                    {"size": [2048, 2048], "counts": counts.encode("ascii")}
                )
                if not (np.array_equal(decoded.astype(bool), labels == count)):
                    raise ValueError(
                        "RLE round trip changed the predicted instance mask"
                    )
                seen_ids.add(filament_id)
                writer.writerow(
                    {"filament_id": filament_id, "segmentation_rle": counts}
                )
            audit.append(
                {
                    "filename": filename,
                    "predicted_instances": count,
                    "foreground_pixels": int(np.count_nonzero(labels)),
                }
            )
    if not seen_ids and not allow_empty:
        temporary.unlink()
        raise EmptySubmissionError(
            "The model predicted no filaments. Inspect validation and thresholds before submitting."
        )
    # Read the actual CSV back through a parser; validate fields and every RLE.
    with temporary.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not (reader.fieldnames == ["filament_id", "segmentation_rle"]):
            raise ValueError(
                "Submission CSV must contain filament_id and segmentation_rle columns"
            )
        rows = list(reader)
    if not (len(rows) == len(seen_ids)):
        raise ValueError(
            "Submission row count differs from the number of predicted instances"
        )
    valid_stems = {Path(entry["filename"]).stem for entry in audit}
    for row in rows:
        stem, suffix = row["filament_id"].rsplit("_", 1)
        if not (stem in valid_stems and suffix.isdigit()):
            raise ValueError(
                "Submission filament identifier does not match an input image"
            )
        decoded = mask_utils.decode(
            {
                "size": [2048, 2048],
                "counts": row["segmentation_rle"].encode("ascii"),
            }
        )
        if not (decoded.shape == (2048, 2048) and decoded.any()):
            raise ValueError(
                "Submission RLE must decode to a nonempty native-resolution mask"
            )
    temporary.replace(output_path)
    audit = pd.DataFrame(audit)
    audit.to_csv(
        output_path.with_name(output_path.stem + "_audit.csv"), index=False
    )
    return audit

"""Validate and repair overlapping masks in an existing competition CSV."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import click
import numpy as np
from pycocotools import mask as mask_utils

FIELDS = ["filament_id", "segmentation_rle"]
SHAPE = (2048, 2048)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Submission columns must be {FIELDS}")
        rows = list(reader)
    seen: set[str] = set()
    for row in rows:
        identifier = row.get("filament_id") or ""
        stem, separator, suffix = identifier.rpartition("_")
        if (
            not stem
            or not separator
            or not suffix.isascii()
            or not suffix.isdigit()
            or int(suffix) < 1
            or identifier in seen
            or None in row
        ):
            raise ValueError(f"Invalid or duplicate filament ID: {identifier}")
        seen.add(identifier)
    return rows


def _group_rows(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["filament_id"].rsplit("_", 1)[0]].append(row)
    return grouped


def _decode_mask(row: dict[str, str]) -> np.ndarray:
    counts = row.get("segmentation_rle") or ""
    if not counts or any(char in counts for char in "\"'"):
        raise ValueError(f"Invalid RLE: {row['filament_id']}")
    try:
        mask = mask_utils.decode(
            {"size": list(SHAPE), "counts": counts.encode("ascii")}
        )
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid RLE: {row['filament_id']}") from error
    if mask.shape != SHAPE or not mask.any():
        raise ValueError(f"Empty or invalid mask: {row['filament_id']}")
    return mask.astype(bool)


def validate_submission(
    path: Path, *, allow_empty: bool = False
) -> dict[str, int]:
    """Check CSV fields, unique IDs, native RLEs, and disjoint masks per image."""
    rows = _read_rows(path)
    if not rows and not allow_empty:
        raise ValueError("Submission contains no filament masks")
    grouped = _group_rows(rows)
    foreground_pixels = 0
    for image, image_rows in grouped.items():
        occupied = np.zeros(SHAPE, dtype=bool)
        for row in image_rows:
            mask = _decode_mask(row)
            if np.any(occupied & mask):
                raise ValueError(
                    f"Overlapping masks in {image}: {row['filament_id']}"
                )
            occupied |= mask
        foreground_pixels += int(occupied.sum())
    return {
        "images": len(grouped),
        "masks": len(rows),
        "foreground_pixels": foreground_pixels,
    }


def repair_submission(source: Path, output: Path) -> dict[str, int]:
    """Trim shared pixels from later rows and atomically write a verified CSV.

    Row order determines pixel ownership because submission CSVs contain no
    confidence scores. Preserve IDs, disconnected pieces, and the foreground
    union; drop only masks completely covered by earlier rows. Source and
    output may refer to the same file.
    """
    rows = _read_rows(source)
    changed = removed = pixels = 0
    dropped: set[str] = set()
    for image_rows in _group_rows(rows).values():
        occupied = np.zeros(SHAPE, dtype=bool)
        for row in image_rows:
            mask = _decode_mask(row)
            overlap = int(np.count_nonzero(mask & occupied))
            if overlap:
                changed += 1
                pixels += overlap
                mask &= ~occupied
                if not mask.any():
                    dropped.add(row["filament_id"])
                    removed += 1
                    continue
                row["segmentation_rle"] = mask_utils.encode(
                    np.asfortranarray(mask, dtype=np.uint8)
                )["counts"].decode("ascii")
            occupied |= mask
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        suffix=".csv",
        prefix=f".{output.stem}_",
        dir=output.parent,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(
                row for row in rows if row["filament_id"] not in dropped
            )
            stream.close()
            stats = validate_submission(temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        **stats,
        "changed_masks": changed,
        "removed_masks": removed,
        "removed_pixel_assignments": pixels,
    }


@click.command()
@click.argument(
    "source", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write repaired CSV here; omit to validate only.",
)
def main(source: Path, output: Path | None) -> None:
    """Validate SOURCE, or repair its overlaps when --output is supplied."""
    try:
        stats = (
            repair_submission(source, output)
            if output is not None
            else validate_submission(source)
        )
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(", ".join(f"{name}={value}" for name, value in stats.items()))


if __name__ == "__main__":
    main()

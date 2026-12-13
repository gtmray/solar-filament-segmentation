"""Generate a competition CSV using a training-free CPU baseline."""

import csv
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import click
import cv2
from pycocotools import mask as mask_utils

from .classical import BaselineConfig, make_baselines
from .evaluate import labels_to_rles


@click.command()
@click.option(
    "--data-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default="MAGFiLO_1.0_Kaggle_2026",
    show_default=True,
)
@click.option(
    "--model",
    type=click.Choice(list(make_baselines())),
    default="kmeans",
    show_default=True,
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default="artifacts/baseline_kmeans/submission.csv",
    show_default=True,
)
def main(data_root, model, output):
    """Predict every test image and export validated COCO compressed RLE counts."""
    test_dir = data_root / "test/test_images"
    images = sorted(
        path
        for path in test_dir.glob("*")
        if path.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )
    if not images:
        raise click.ClickException(f"No test images found in {test_dir}")
    if len({path.stem for path in images}) != len(images):
        raise click.ClickException("Test filenames must have unique stems")
    config = BaselineConfig()
    detector = make_baselines(config)[model]
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = []
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output.parent,
            suffix=".csv.tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(
                stream, fieldnames=["filament_id", "segmentation_rle"]
            )
            writer.writeheader()
            for index, path in enumerate(images, 1):
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise click.ClickException(f"Cannot read {path}")
                if image.shape != (2048, 2048):
                    raise click.ClickException(
                        f"Expected 2048 x 2048 image: {path}"
                    )
                encoded = labels_to_rles(detector.predict(image))
                for instance, rle in enumerate(encoded, 1):
                    counts = rle["counts"].decode("ascii")
                    restored = {
                        "size": [2048, 2048],
                        "counts": counts.encode("ascii"),
                    }
                    if mask_utils.area(restored) <= 0:
                        raise click.ClickException(
                            f"Empty predicted instance: {path}"
                        )
                    writer.writerow(
                        {
                            "filament_id": f"{path.stem}_{instance}",
                            "segmentation_rle": counts,
                        }
                    )
                audit.append(
                    {"filename": path.name, "instances": len(encoded)}
                )
                click.echo(
                    f"[{index}/{len(images)}] {path.name}: {len(encoded)} instances"
                )
        if not any(row["instances"] for row in audit):
            raise click.ClickException(
                "No filaments predicted; no submission written"
            )
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    manifest = {
        "model": model,
        "config": asdict(config),
        "test_directory": str(test_dir.resolve()),
        "images": audit,
        "submission_rows": sum(row["instances"] for row in audit),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    click.echo(f"Saved {manifest['submission_rows']} filaments to {output}")


if __name__ == "__main__":
    main()

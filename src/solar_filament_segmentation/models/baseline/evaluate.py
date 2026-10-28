"""Run fixed baselines against independent COCO annotation sets on CPU."""

import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import click
import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .classical import BaselineConfig, make_baselines


def labels_to_rles(labels):
    """Encode components without allocating a full-image mask per instance."""
    height, width = labels.shape
    result = []
    for label, bounds in enumerate(ndi.find_objects(labels), 1):
        if bounds is None:
            continue
        ys, xs = bounds
        x, y = np.nonzero((labels[bounds] == label).T)
        positions = (x + xs.start) * height + y + ys.start
        cuts = np.flatnonzero(np.diff(positions) > 1)
        starts = positions[np.r_[0, cuts + 1]]
        ends = positions[np.r_[cuts, len(positions) - 1]] + 1
        counts = np.empty(2 * len(starts) + 1, dtype=np.int64)
        counts[0] = starts[0]
        counts[1:-1:2] = ends - starts
        counts[2:-1:2] = starts[1:] - ends[:-1]
        counts[-1] = height * width - ends[-1]
        result.append(
            mask_utils.frPyObjects(
                {"size": [height, width], "counts": counts.tolist()},
                height,
                width,
            )
        )
    return result


def instance_metrics(predicted, truth):
    """Notebook-compatible class-agnostic PQ (strict IoU > .5) and Dice."""
    n_pred, n_true = len(predicted), len(truth)
    ious = (
        mask_utils.iou(predicted, truth, [0] * n_true)
        if n_pred and n_true
        else np.zeros((n_pred, n_true))
    )
    matched = np.array([], dtype=float)
    if n_pred and n_true:
        reward = (ious > 0.5) * (min(n_pred, n_true) + 1 + ious)
        pi, ti = linear_sum_assignment(-reward)
        matched = ious[pi, ti][ious[pi, ti] > 0.5]
    tp = len(matched)
    denominator = (n_pred + n_true) / 2
    if n_pred and n_true:
        p, t = mask_utils.merge(predicted), mask_utils.merge(truth)
        intersection = float(
            mask_utils.area(mask_utils.merge([p, t], intersect=True))
        )
        dice = (
            2
            * intersection
            / max(1, float(mask_utils.area(p)) + float(mask_utils.area(t)))
        )
    else:
        dice = float(n_pred == n_true)
    return {
        "pq": float(matched.sum() / denominator) if denominator else 1.0,
        "semantic_dice": dice,
        "tp": tp,
        "fp": n_pred - tp,
        "fn": n_true - tp,
        "iou_sum": float(matched.sum()),
    }


def annotation_rle(segmentation, height, width):
    """Support COCO polygons, compressed RLE, and uncompressed RLE."""
    if isinstance(segmentation, list):
        return mask_utils.merge(
            mask_utils.frPyObjects(segmentation, height, width)
        )
    if isinstance(segmentation["counts"], list):
        return mask_utils.frPyObjects(segmentation, height, width)
    return segmentation


@click.command()
@click.option(
    "--data-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default="MAGFiLO_1.0_Kaggle_2026",
    show_default=True,
)
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default="artifacts/baselines",
    show_default=True,
)
@click.option(
    "--limit",
    type=click.IntRange(min=0),
    default=20,
    show_default=True,
    help="Number of unique images; 0 means all.",
)
@click.option(
    "--seed", type=click.IntRange(min=0), default=42, show_default=True
)
@click.option(
    "--models",
    "model_names",
    type=click.Choice(list(make_baselines())),
    multiple=True,
    default=tuple(make_baselines()),
    show_default=True,
    help="Repeat this option to select multiple models.",
)
@click.option(
    "--folds",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional notebook fold_assignments.csv.",
)
@click.option(
    "--fold",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Fold to evaluate when --folds is given.",
)
def main(data_root, output, limit, seed, model_names, folds, fold):
    """Run fixed baselines against independent COCO annotation sets on CPU."""
    annotation_path = (
        data_root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    )
    coco = json.loads(annotation_path.read_text())
    by_file, annotations = defaultdict(list), defaultdict(list)
    for image in coco["images"]:
        by_file[image["file_name"]].append(image)
    for annotation in coco["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    filenames = sorted(by_file)
    if folds:
        fold_frame = pd.read_csv(folds)
        selected = set(fold_frame.loc[fold_frame.fold == fold, "filename"])
        filenames = [name for name in filenames if name in selected]
    if not filenames:
        raise click.ClickException("No images selected")
    if limit and limit < len(filenames):
        filenames = sorted(
            np.random.default_rng(seed)
            .choice(filenames, limit, replace=False)
            .tolist()
        )
    config = BaselineConfig()
    models = make_baselines(config)
    rows, timings = [], defaultdict(list)
    for index, filename in enumerate(filenames, 1):
        image = cv2.imread(
            str(data_root / "train/train_images" / filename),
            cv2.IMREAD_GRAYSCALE,
        )
        if image is None:
            raise FileNotFoundError(filename)
        truths = []
        for record in by_file[filename]:
            if image.shape != (record["height"], record["width"]):
                raise ValueError(
                    f"Image dimensions disagree with annotations: {filename}"
                )
            truths.append(
                (
                    record["id"],
                    [
                        annotation_rle(a["segmentation"], *image.shape)
                        for a in annotations[record["id"]]
                    ],
                )
            )
        for name in model_names:
            started = time.perf_counter()
            labels = models[name].predict(image)
            timings[name].append(time.perf_counter() - started)
            predicted = labels_to_rles(labels)
            for image_id, truth in truths:
                rows.append(
                    {
                        "model": name,
                        "filename": filename,
                        "image_id": image_id,
                        **instance_metrics(predicted, truth),
                    }
                )
        click.echo(f"[{index}/{len(filenames)}] {filename}")
    frame = pd.DataFrame(rows)
    summary = []
    for name, group in frame.groupby("model"):
        per_image = group.groupby("filename").mean(numeric_only=True)
        denominator = per_image.tp.sum() + 0.5 * (
            per_image.fp.sum() + per_image.fn.sum()
        )
        summary.append(
            {
                "model": name,
                "images": len(per_image),
                "annotation_sets": len(group),
                "macro_pq": per_image.pq.mean(),
                "aggregate_pq": (
                    per_image.iou_sum.sum() / denominator
                    if denominator
                    else 1.0
                ),
                "semantic_dice": per_image.semantic_dice.mean(),
                "seconds_per_image": np.mean(timings[name]),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_annotation.csv", index=False)
    result = pd.DataFrame(summary).sort_values("macro_pq", ascending=False)
    result.to_csv(output / "summary.csv", index=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "config": asdict(config),
                "data_root": str(data_root.resolve()),
                "annotation_path": str(annotation_path.resolve()),
                "seed": seed,
                "filenames": filenames,
                "models": model_names,
                "folds": str(folds) if folds else None,
                "fold": fold if folds else None,
                "limit": limit,
                "numpy": np.__version__,
                "opencv": cv2.__version__,
            },
            indent=2,
        )
        + "\n"
    )
    click.echo(result.to_string(index=False))


if __name__ == "__main__":
    main()

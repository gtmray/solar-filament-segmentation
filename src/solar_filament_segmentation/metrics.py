"""PQ, overlap diagnostics, and independent-annotator aggregation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment

from .postprocessing import labels_to_rles


@lru_cache(maxsize=4)
def ground_truth_rles(repo, image_id):
    """Encode independent ground-truth masks as compressed COCO RLE.

    Parameters
    ----------
    repo : FilamentRepository
        Source of independent instance masks.
    image_id : str
        Annotator-prefixed image identifier.

    Returns
    -------
    list of dict
        COCO compressed RLE objects retaining instance overlaps.
    """
    return [
        mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
        for mask in repo.masks(image_id)
    ]


def instance_metrics(predicted_rles, truth_rles):
    """Compute standard PQ and overlap diagnostics for a single annotation set.

    Parameters
    ----------
    predicted_rles, truth_rles : list of dict
        COCO compressed RLE objects with counts bytes and size.

    Returns
    -------
    dict
        PQ, matching statistics, union Dice, and relation diagnostics. Matched
        Dice/IoU are zero when there are no matches, except empty/empty is one.
    """
    n_pred, n_true = len(predicted_rles), len(truth_rles)
    ious = (
        mask_utils.iou(predicted_rles, truth_rles, [0] * n_true)
        if n_pred and n_true
        else np.zeros((n_pred, n_true))
    )
    matched = np.array([], dtype=float)
    if n_pred and n_true:
        # Maximize valid match cardinality first, summed IoU second.
        reward = (ious > 0.5) * (min(n_pred, n_true) + 1) + ious * (ious > 0.5)
        pi, ti = linear_sum_assignment(-reward)
        matched = ious[pi, ti][ious[pi, ti] > 0.5]
    tp = len(matched)
    fp, fn = n_pred - tp, n_true - tp
    denominator = tp + 0.5 * (fp + fn)
    overlap = np.zeros((n_pred, n_true), dtype=float)
    for pi, p in enumerate(predicted_rles):
        for ti, t in enumerate(truth_rles):
            if ious[pi, ti] > 0:
                intersection = float(
                    mask_utils.area(mask_utils.merge([p, t], intersect=True))
                )
                overlap[pi, ti] = intersection / max(
                    1,
                    min(float(mask_utils.area(p)), float(mask_utils.area(t))),
                )
    fragmentation = int(((overlap > 0.1).sum(axis=0) > 1).sum())
    merges = int(((overlap > 0.1).sum(axis=1) > 1).sum())
    if n_pred and n_true:
        pred_union, true_union = (
            mask_utils.merge(predicted_rles),
            mask_utils.merge(truth_rles),
        )
        intersection = float(
            mask_utils.area(
                mask_utils.merge([pred_union, true_union], intersect=True)
            )
        )
        union_dice = (
            2
            * intersection
            / max(
                1,
                float(mask_utils.area(pred_union))
                + float(mask_utils.area(true_union)),
            )
        )
    else:
        union_dice = float(n_pred == n_true)
    return {
        "pq": float(matched.sum() / denominator) if denominator else 1.0,
        "sq": (
            float(matched.mean()) if tp else float(not n_pred and not n_true)
        ),
        "rq": float(tp / denominator) if denominator else 1.0,
        "matched_iou": (
            float(matched.mean()) if tp else float(not n_pred and not n_true)
        ),
        "matched_dice": (
            float((2 * matched / (1 + matched)).mean())
            if tp
            else float(not n_pred and not n_true)
        ),
        "semantic_dice": union_dice,
        "semantic_iou": union_dice / max(1e-12, 2 - union_dice),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou_sum": float(matched.sum()),
        "fragments": fragmentation,
        "merges": merges,
    }


def evaluate_prediction(repo, filename, labels):
    """Score a physical observation against each of its independent experts.

    Parameters
    ----------
    repo : FilamentRepository
        Source of masks and per-image annotator identifiers.
    filename : str
        Physical observation filename.
    labels : numpy.ndarray
        Predicted integer instance map.

    Returns
    -------
    list of dict
        One metrics record per independent annotator.
    """
    prediction = labels_to_rles(labels)
    return [
        {
            "filename": filename,
            "image_id": image_id,
            **instance_metrics(prediction, ground_truth_rles(repo, image_id)),
        }
        for image_id in repo.by_file[filename]
    ]


def summarize_metrics(frame):
    """Average experts within images, and provide macro and aggregate PQ.

    Parameters
    ----------
    frame : pandas.DataFrame
        Per-annotator metrics including filename, PQ, TP, FP, and FN.

    Returns
    -------
    dict
        Image-macro PQ, aggregate PQ, Dice, and split/merge diagnostics.
    """
    per_image = frame.groupby("filename").mean(numeric_only=True)
    denominator = per_image.tp.sum() + 0.5 * (
        per_image.fp.sum() + per_image.fn.sum()
    )
    return {
        "macro_pq": float(per_image.pq.mean()),
        "aggregate_pq": (
            float(per_image.iou_sum.sum() / denominator)
            if denominator
            else 1.0
        ),
        "semantic_dice": float(per_image.semantic_dice.mean()),
        "semantic_iou": float(per_image.semantic_iou.mean()),
        "sq": float(per_image.sq.mean()),
        "rq": float(per_image.rq.mean()),
        "matched_iou": float(per_image.matched_iou.mean()),
        "matched_dice": float(per_image.matched_dice.mean()),
        "fragments_per_image": float(per_image.fragments.mean()),
        "merges_per_image": float(per_image.merges.mean()),
    }

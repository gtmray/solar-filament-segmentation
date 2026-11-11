"""Postprocessing calibration and reporting on the fixed yearly validation set."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from .metrics import evaluate_prediction, summarize_metrics
from .postprocessing import PostprocessConfig, reconstruct_instances


def calibration_candidates(smoke: bool = False) -> list[PostprocessConfig]:
    """Return a deterministic coarse search over acceptance and separation."""
    if smoke:
        return [
            PostprocessConfig(threshold=0.45),
            PostprocessConfig(threshold=0.55, method="watershed"),
        ]
    return [PostprocessConfig()] + [
        PostprocessConfig(
            threshold=threshold, min_confidence=0.35, method=method
        )
        for threshold in (0.25, 0.35, 0.45, 0.55, 0.65)
        for method in ("components", "hysteresis", "watershed")
    ]


def _refinement_stages() -> Iterator[
    tuple[str, tuple[float | int | str, ...]]
]:
    yield "min_confidence", (0.35, 0.45, 0.5, 0.55, 0.65)
    yield "threshold", (0.25, 0.35, 0.45, 0.55, 0.65)
    yield "method", ("components", "hysteresis", "watershed")
    yield "min_area", (20, 40, 80, 120, 200)
    yield "closing_radius", (0, 1, 2)
    yield "seed_threshold", (0.55, 0.65, 0.75, 0.85)
    yield "boundary_threshold", (0.35, 0.5, 0.65)
    yield "distance_threshold", (0.05, 0.1, 0.2)


def search_postprocessing(
    score: Callable[[PostprocessConfig], dict[str, float]],
    *,
    smoke: bool = False,
) -> tuple[PostprocessConfig, pd.DataFrame]:
    """Tune reconstruction with at most 44 deterministic scoring passes.

    Parameters
    ----------
    score : callable
        Score one configuration on calibration observations only. The result
        must include ``macro_pq``; other summary metrics are retained.
    smoke : bool, optional
        Evaluate only the two inexpensive smoke configurations.

    Returns
    -------
    PostprocessConfig
        Highest calibration PQ, resolving ties in evaluation order.
    pandas.DataFrame
        Every unique candidate and its calibration metrics, ordered by PQ.
    """
    results: dict[PostprocessConfig, dict] = {}
    best = PostprocessConfig()
    best_score = -math.inf
    with tqdm(desc="OOF postprocessing calibration", unit="candidate") as bar:

        def evaluate(params: PostprocessConfig) -> None:
            nonlocal best, best_score
            if params in results:
                return
            summary = score(params)
            value = float(summary["macro_pq"])
            if not math.isfinite(value):
                raise ValueError("Calibration returned non-finite macro PQ")
            results[params] = {**asdict(params), **summary}
            if value > best_score:
                best, best_score = params, value
            bar.update()

        for params in calibration_candidates(smoke):
            evaluate(params)
        if not smoke:
            for field, values in _refinement_stages():
                if field == "seed_threshold" and best.method == "components":
                    continue
                if (
                    field in {"boundary_threshold", "distance_threshold"}
                    and best.method != "watershed"
                ):
                    continue
                base = best
                for value in values:
                    if field == "seed_threshold" and value < base.threshold:
                        continue
                    evaluate(replace(base, **{field: value}))
            base = best
            for threshold in (
                round(base.threshold - 0.05, 2),
                round(base.threshold + 0.05, 2),
            ):
                if not 0.25 <= threshold <= 0.65:
                    continue
                if (
                    base.method == "hysteresis"
                    and threshold > base.seed_threshold
                ):
                    continue
                evaluate(replace(base, threshold=threshold))
    table = pd.DataFrame(results.values()).sort_values(
        "macro_pq", ascending=False, kind="stable"
    )
    return best, table


def score_cached_predictions(repo, oof_paths, filenames, params):
    """Score cached OOF maps against independent expert annotation sets.

    Parameters
    ----------
    repo : FilamentRepository
        Ground-truth mask repository.
    oof_paths : dict
        Filename to OOF probability cache path.
    filenames : list of str
        Observations to score.
    params : PostprocessConfig
        Instance reconstruction settings.

    Returns
    -------
    pandas.DataFrame
        Metrics per observation and independent expert.
    """
    scores = []
    for filename in filenames:
        probabilities = np.load(oof_paths[filename]).astype(np.float32)
        labels = reconstruct_instances(probabilities, params)
        scores.extend(evaluate_prediction(repo, filename, labels))
    return pd.DataFrame(scores)


def calibrate(repo, observations, oof_paths, cfg, run_dir):
    """Select reconstruction settings using OOF predictions and save reports.

    Parameters
    ----------
    repo : FilamentRepository
        Ground-truth repository.
    observations : pandas.DataFrame
        Observation table with fold assignments.
    oof_paths : dict
        Filename to probability cache generated without that image's fold.
    cfg : Config
        Experiment profile; tuning and reporting share the validation window.
    run_dir : pathlib.Path
        Destination for calibration and metrics reports.

    Returns
    -------
    tuple of PostprocessConfig, dict, pandas.DataFrame
        Selected settings, holdout summary, and per-annotator holdout metrics.
    """
    available = observations[
        observations.filename.isin(oof_paths) & (observations.fold == 0)
    ]
    report_files = sorted(available.filename)
    calibration_files = report_files
    if not report_files:
        raise ValueError("No yearly validation predictions available")
    if set(oof_paths) != set(report_files):
        raise ValueError(
            "Prediction caches must contain only validation observations"
        )

    best_params, calibration_table = search_postprocessing(
        lambda params: summarize_metrics(
            score_cached_predictions(
                repo, oof_paths, calibration_files, params
            )
        ),
        smoke=cfg.profile == "smoke",
    )
    calibration_table.to_csv(
        run_dir / "postprocessing_search.csv", index=False
    )
    (run_dir / "postprocessing.json").write_text(
        json.dumps(asdict(best_params), indent=2)
    )
    logger.info(
        "Calibration results:\n{}",
        calibration_table.head(8).to_string(index=False),
    )
    report_metrics = score_cached_predictions(
        repo, oof_paths, report_files, best_params
    )
    report_summary = summarize_metrics(report_metrics)
    logger.info(
        "SMOKE ONLY — not a performance estimate"
        if cfg.profile == "smoke"
        else "Yearly validation (also used for postprocessing tuning; not an independent holdout)"
    )
    logger.info("Holdout metrics: {}", report_summary)
    report_metrics.to_csv(run_dir / "holdout_metrics.csv", index=False)
    image_metrics = report_metrics.groupby("filename").mean(numeric_only=True)
    image_metrics.to_csv(run_dir / "holdout_per_image.csv")
    metric_intervals(report_metrics, cfg.seed).to_csv(
        run_dir / "metric_intervals.csv", index=False
    )
    all_oof_metrics = score_cached_predictions(
        repo, oof_paths, sorted(oof_paths), best_params
    )
    all_oof_metrics.to_csv(run_dir / "oof_metrics.csv", index=False)
    logger.info(
        "All-OOF score (includes postprocessing calibration images): {}",
        summarize_metrics(all_oof_metrics),
    )
    return best_params, report_summary, report_metrics


def metric_intervals(metrics, seed=2026, repetitions=2000):
    """Bootstrap physical observations after averaging independent experts."""
    per_image = metrics.groupby("filename").mean(numeric_only=True)
    rng = np.random.default_rng(seed)
    rows = []
    for metric in (
        "pq",
        "sq",
        "rq",
        "semantic_dice",
        "matched_iou",
        "matched_dice",
        "fragments",
        "merges",
    ):
        values = per_image[metric].to_numpy()
        # Bounded allocations also work for a larger future training set.
        means = np.array(
            [
                rng.choice(values, len(values), replace=True).mean()
                for _ in range(repetitions)
            ]
        )
        low, high = np.quantile(means, [0.025, 0.975])
        rows.append(
            dict(
                metric=metric,
                mean=values.mean(),
                ci_low=low,
                ci_high=high,
                images=len(values),
            )
        )
    return pd.DataFrame(rows)

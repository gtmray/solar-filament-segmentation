"""Out-of-fold calibration with a separate fold-zero reporting set."""

import itertools
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from .metrics import evaluate_prediction, summarize_metrics
from .postprocessing import PostprocessConfig, reconstruct_instances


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
        Experiment profile; smoke reuses its tiny holdout for calibration.
    run_dir : pathlib.Path
        Destination for calibration and metrics reports.

    Returns
    -------
    tuple of PostprocessConfig, dict, pandas.DataFrame
        Selected settings, holdout summary, and per-annotator holdout metrics.
    """
    available = observations[observations.filename.isin(oof_paths)]
    calibration_files = sorted(available.loc[available.fold != 0, "filename"])
    report_files = sorted(available.loc[available.fold == 0, "filename"])
    if cfg.profile == "smoke":
        calibration_files = report_files
    elif not calibration_files or not report_files:
        raise ValueError(
            "Use fold 0 plus at least one other fold for separate calibration/reporting."
        )

    # A bounded, reproducible coarse search avoids hundreds of image-level passes.
    candidates = [
        PostprocessConfig(threshold=t, min_area=a, method=method)
        for t, a, method in itertools.product(
            [0.35, 0.45, 0.55], [40, 120], ["components", "watershed"]
        )
    ]
    candidates += [
        PostprocessConfig(closing_radius=2, threshold=t) for t in [0.4, 0.5]
    ]
    if cfg.profile == "smoke":
        candidates = [
            PostprocessConfig(threshold=0.45),
            PostprocessConfig(threshold=0.55, method="watershed"),
        ]
    calibration_results = []
    for params in tqdm(candidates, desc="OOF postprocessing calibration"):
        summary = summarize_metrics(
            score_cached_predictions(
                repo, oof_paths, calibration_files, params
            )
        )
        calibration_results.append({**asdict(params), **summary})
    calibration_table = pd.DataFrame(calibration_results).sort_values(
        "macro_pq", ascending=False, kind="stable"
    )
    best_row = calibration_table.iloc[0]
    best_params = PostprocessConfig(
        **{
            key: (
                best_row[key].item()
                if isinstance(best_row[key], np.generic)
                else best_row[key]
            )
            for key in asdict(PostprocessConfig())
        }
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
        else "Fold 0 postprocessing holdout"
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

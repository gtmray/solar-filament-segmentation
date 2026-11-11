"""Paper figures and tables comparing independently evaluated model runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.registry import model_name
from .common import plt, save_figure


def write_comparison(experiments, config):
    """Compare the same held-out physical observations with bootstrap intervals."""
    signature = asdict(config)
    for key in (
        "output_root",
        "diagram_root",
        "checkpoint_root",
        "data_root",
        "resume",
        "run_training",
        "run_submission",
    ):
        signature.pop(key)
    digest = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()[:10]
    directory = Path(config.output_root) / f"model_comparison_{digest}"
    directory.mkdir(parents=True, exist_ok=True)
    rows, tables = [], []
    expected_images = None
    for experiment in experiments:
        metrics_file = experiment.run_dir / "holdout_metrics.csv"
        manifest_file = experiment.run_dir / "evaluation_manifest.json"
        if not metrics_file.is_file() or not manifest_file.is_file():
            continue
        metrics = (
            pd.read_csv(metrics_file)
            .groupby("filename")
            .mean(numeric_only=True)
        )
        images = set(metrics.index)
        if expected_images is not None and images != expected_images:
            raise ValueError(
                "Model comparison requires identical holdout observations"
            )
        expected_images = images
        manifest = json.loads(manifest_file.read_text())
        intervals = pd.read_csv(
            experiment.run_dir / "metric_intervals.csv"
        ).set_index("metric")
        name = getattr(experiment, "name", None) or model_name(
            experiment.config
        )
        submissions = sorted(
            experiment.run_dir.glob("*submission*_manifest.json")
        )
        efficiency = (
            json.loads(submissions[0].read_text()) if submissions else {}
        )
        rows.append(
            {
                "model": name,
                "profile": config.profile,
                **manifest["holdout_summary"],
                "pq_ci_low": intervals.loc["pq", "ci_low"],
                "pq_ci_high": intervals.loc["pq", "ci_high"],
                "holdout_images": len(metrics),
                "run_dir": str(experiment.run_dir),
                "uncached_prediction_seconds_per_image": efficiency.get(
                    "uncached_prediction_seconds_per_image"
                ),
                "segmentation_ensemble_parameters": efficiency.get(
                    "segmentation_ensemble_parameters"
                ),
                "interpretation": "smoke only"
                if config.profile == "smoke"
                else "shared yearly validation",
            }
        )
        tables.append(metrics.assign(model=name).reset_index())
    if not rows:
        return directory
    table = pd.DataFrame(rows).sort_values(
        "macro_pq", ascending=False, kind="stable"
    )
    table.to_csv(directory / "model_comparison.csv", index=False)
    table[
        [
            "model",
            "macro_pq",
            "semantic_dice",
            "matched_iou",
            "fragments_per_image",
            "merges_per_image",
        ]
    ].to_latex(
        directory / "model_comparison.tex",
        index=False,
        float_format="%.4f",
        escape=True,
    )
    pd.concat(tables, ignore_index=True).to_csv(
        directory / "per_image_comparison.csv", index=False
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, max(3.5, len(table) * 0.45)))
    positions = np.arange(len(table))
    for ax, metric, title in zip(
        axes,
        ("macro_pq", "semantic_dice", "matched_iou"),
        ("Panoptic quality", "Foreground Dice", "Matched IoU"),
        strict=True,
    ):
        ax.barh(positions, table[metric], color="#0072B2")
        if metric == "macro_pq":
            ax.errorbar(
                table[metric],
                positions,
                xerr=np.maximum(
                    0,
                    np.vstack(
                        [
                            table[metric] - table.pq_ci_low,
                            table.pq_ci_high - table[metric],
                        ]
                    ),
                ),
                fmt="none",
                ecolor="black",
                capsize=3,
            )
        ax.set(
            yticks=positions,
            yticklabels=table.model
            if metric == "macro_pq"
            else [""] * len(table),
            xlim=(0, 1),
            title=title,
            xlabel="Score",
        )
        ax.invert_yaxis()
    if config.profile == "smoke":
        fig.suptitle("SMOKE CHECK ONLY — not a performance estimate")
    fig.tight_layout()
    save_figure(fig, directory, "model_comparison")
    measured = table.dropna(subset=["uncached_prediction_seconds_per_image"])
    if len(measured):
        fig, ax = plt.subplots(figsize=(8, max(3, len(measured) * 0.45)))
        ax.barh(
            measured.model,
            measured.uncached_prediction_seconds_per_image,
            color="#009E73",
        )
        ax.set(
            xlabel="Seconds per image (all folds; uncached forwards)",
            title="Inference cost (excludes model loading, disk I/O, and RLE)",
        )
        ax.invert_yaxis()
        fig.tight_layout()
        save_figure(fig, directory, "inference_cost")
    (directory / "comparison_manifest.json").write_text(
        json.dumps(
            {
                "models": table.model.tolist(),
                "profile": config.profile,
                "interval": "95% percentile bootstrap over physical observations, experts averaged first",
                "selection_note": "Yearly validation is shared by tuning and reporting; choosing a winner introduces selection bias.",
                "runs": [str(e.run_dir) for e in experiments],
            },
            indent=2,
        )
    )
    return directory

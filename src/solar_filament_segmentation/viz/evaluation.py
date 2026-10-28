"""Holdout score distributions and difficult observation overlays."""

from __future__ import annotations

import numpy as np

from ..postprocessing import reconstruct_instances
from .common import plt, save_figure


def plot_evaluation(repo, report_metrics, oof_paths, best_params, diagram_dir):
    """Render experiment diagnostics to PNG files."""
    image_metrics = report_metrics.groupby("filename").mean(numeric_only=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, column in zip(
        axes.flat,
        ["pq", "sq", "rq", "matched_iou", "matched_dice", "semantic_dice"],
        strict=True,
    ):
        ax.hist(image_metrics[column], bins=15, range=(0, 1))
        ax.set(title=f"Holdout {column}", xlabel="Score", ylabel="Images")
    fig.tight_layout()
    save_figure(fig, diagram_dir, "holdout_scores")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, column, title in zip(
        axes,
        ("fragments", "merges"),
        (
            "Fragmentation (one truth → multiple predictions)",
            "Merging (multiple truths → one prediction)",
        ),
        strict=True,
    ):
        values = image_metrics[column]
        ax.hist(
            values,
            bins=np.arange(-0.5, max(1, np.ceil(values.max())) + 1.5),
            color="#D55E00",
        )
        ax.set(
            title=title,
            xlabel="Relations per image (expert mean)",
            ylabel="Images",
        )
    fig.tight_layout()
    save_figure(fig, diagram_dir, "instance_relations")

    # Inspect a difficult held-out observation rather than selecting the best example.
    worst_file = image_metrics.pq.idxmin()
    probabilities = np.load(oof_paths[worst_file]).astype(np.float32)
    prediction_labels = reconstruct_instances(probabilities, best_params)
    truth_labels = repo.labels(repo.by_file[worst_file][0])
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(repo.image(worst_file), cmap="gray")
    axes[0].set_title(worst_file)
    axes[1].imshow(probabilities[0], cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("OOF foreground probability")
    for ax, labels, title in [
        (axes[2], truth_labels, "One expert's instances"),
        (axes[3], prediction_labels, "Predicted instances"),
    ]:
        ax.imshow(repo.image(worst_file), cmap="gray")
        ax.imshow(
            np.ma.masked_equal(labels, 0),
            cmap="turbo",
            alpha=0.7,
            interpolation="nearest",
        )
        ax.set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, diagram_dir, "holdout_example")

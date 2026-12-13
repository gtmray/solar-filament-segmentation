"""Training loss and checkpoint-validation PQ curves."""

from __future__ import annotations

import pandas as pd

from .common import plt, save_figure


def plot_training(checkpoint_paths, diagram_dir):
    """Render experiment diagnostics to PNG files."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    histories = []
    for path in checkpoint_paths:
        history = pd.read_csv(path.parent / "history.csv")
        histories.append(history)
        axes[0].plot(history.epoch, history.loss, label=path.parent.name)
        if "val_loss" in history:
            selected = history.dropna(subset=["val_loss"])
            axes[0].plot(
                selected.epoch, selected.val_loss, linestyle="--", alpha=0.8
            )
        selected = history.dropna(subset=["pq"])
        axes[1].plot(
            selected.epoch, selected.pq, marker="o", label=path.parent.name
        )
        if "val_semantic_dice" in history:
            selected = history.dropna(subset=["val_semantic_dice"])
            axes[2].plot(
                selected.epoch,
                selected.val_semantic_dice,
                label=path.parent.name,
            )
    axes[0].set(
        title="Objective (solid: train; dashed: validation)",
        xlabel="Epoch",
        ylabel="Loss",
    )
    axes[1].set(
        title="Checkpoint validation PQ (fixed subset)",
        xlabel="Epoch",
        ylim=(0, 1),
    )
    axes[2].set(
        title="Validation foreground Dice",
        xlabel="Epoch",
        ylabel="Dice",
        ylim=(0, 1),
    )
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, diagram_dir, "training_curves")

    combined = pd.concat(histories, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, prefix, title in zip(
        axes,
        ("loss_", "val_loss_"),
        ("Training components", "Fixed validation components"),
        strict=True,
    ):
        for column in combined.columns:
            if column.startswith(prefix):
                means = combined.groupby("epoch")[column].mean().dropna()
                ax.plot(
                    means.index,
                    means,
                    marker=".",
                    label=column.removeprefix(prefix),
                )
        ax.set(
            title=title,
            xlabel="Epoch",
            ylabel="Unweighted loss (mean across folds)",
        )
        if ax.lines:
            ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, diagram_dir, "loss_components")


def plot_detector_training(checkpoint_paths, diagram_dir):
    """Export detector train/validation objectives and detection mAP separately."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for path in checkpoint_paths:
        history = pd.read_csv(path.parent / "detector/results.csv")
        history.columns = history.columns.str.strip()
        for column in history:
            if "loss" in column:
                axes[0].plot(
                    history.epoch,
                    history[column],
                    linestyle="--" if column.startswith("val/") else "-",
                    label=f"{path.parent.name} {column}",
                )
            elif "mAP50-95" in column:
                axes[1].plot(
                    history.epoch, history[column], label=path.parent.name
                )
    axes[0].set(title="YOLO objectives", xlabel="Epoch", ylabel="Loss")
    axes[1].set(
        title="YOLO validation mAP50–95",
        xlabel="Epoch",
        ylabel="mAP",
        ylim=(0, 1),
    )
    for ax in axes:
        ax.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, diagram_dir, "detector_training")

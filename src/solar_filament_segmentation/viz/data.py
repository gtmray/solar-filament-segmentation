"""Dataset distributions, expert annotations, and training patch previews."""

from __future__ import annotations

import numpy as np

from ..data import FilamentPatchDataset, fold_records
from .common import plt, save_figure


def plot_dataset(repo, observations, diagram_dir):
    """Render experiment diagnostics to PNG files."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    observations.n_instances.hist(bins=25, ax=axes[0])
    axes[0].set(
        title="Filaments per observation (annotator mean)", xlabel="Count"
    )
    observations.timestamp.dt.year.value_counts().sort_index().plot.bar(
        ax=axes[1]
    )
    axes[1].set(title="Training observations by year", ylabel="Images")
    observations.annotation_sets.value_counts().sort_index().plot.bar(
        ax=axes[2]
    )
    axes[2].set(
        title="Independent annotation sets per image", xlabel="Annotation sets"
    )
    fig.tight_layout()
    save_figure(fig, diagram_dir, "dataset")

    example_file = (
        observations.sort_values("n_instances")
        .iloc[len(observations) // 2]
        .filename
    )
    example_ids = repo.by_file[example_file][:3]
    fig, axes = plt.subplots(
        1,
        1 + len(example_ids),
        figsize=(5 * (1 + len(example_ids)), 5),
        squeeze=False,
    )
    axes[0, 0].imshow(repo.image(example_file), cmap="gray")
    axes[0, 0].set_title(example_file)
    for ax, image_id in zip(axes[0, 1:], example_ids, strict=True):
        labels = repo.labels(image_id)
        ax.imshow(repo.image(example_file), cmap="gray")
        ax.imshow(
            np.ma.masked_equal(labels, 0),
            cmap="turbo",
            alpha=0.7,
            interpolation="nearest",
        )
        ax.set_title(f"Annotator set {image_id.split('-')[0]}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, diagram_dir, "annotations")


def plot_patches(repo, records, cfg, diagram_dir):
    """Render experiment diagnostics to PNG files."""
    preview_train, _ = fold_records(records, cfg.folds[0], cfg)
    preview_dataset = FilamentPatchDataset(preview_train, repo, cfg)
    preview_image, preview_target = preview_dataset[0]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(preview_image[0] * 0.25 + 0.5, cmap="gray")
    axes[0].set_title("Training crop")
    for ax, target, title in zip(
        axes[1:],
        preview_target,
        ["Foreground", "Instance boundary", "Interior distance"],
        strict=True,
    ):
        ax.imshow(target, cmap="magma", vmin=0, vmax=1)
        ax.set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, diagram_dir, "training_patch")

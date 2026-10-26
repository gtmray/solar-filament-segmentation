
"""
augmentation_compare.py

Compare original images with the augmentations used for
solar filament segmentation.

Augmentations:
    1. Original
    2. Rotation 90 degrees clockwise
    3. Horizontal flip
    4. Intensity shift +12 gray levels
    5. Intensity shift -12 gray levels

Output:
    augmentation_comparison.png

Layout:
    Rows = 3 images
    Columns = 5 augmentations

Usage:
    python augmentation_compare.py \
        --folder path/to/train_images \
        --data_root path/to/MAGFiLO_1.0_Kaggle_2026

    python augmentation_compare.py \
        --images a.jpeg b.jpeg c.jpeg \
        --data_root path/to/MAGFiLO_1.0_Kaggle_2026
"""

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import locate_dataset, rasterize_instances


def load_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise IOError(f"Cannot load image: {path}")

    return image


def get_annotations(data_root):
    if not data_root:
        return {}

    try:
        dataset = locate_dataset(data_root)
    except FileNotFoundError:
        print("Annotations not found.")
        return {}

    with open(dataset["ann"], "r") as f:
        data = json.load(f)

    images = {im["id"]: im for im in data["images"]}
    annotations_by_image = {}

    for ann in data["annotations"]:
        annotations_by_image.setdefault(
            ann["image_id"], []
        ).append(ann)

    result = {}

    for image_id, info in images.items():
        result[info["file_name"]] = (
            annotations_by_image.get(image_id, [])
        )

    return result


def draw_annotations(ax, mask):
    """Draw boundaries of annotated filaments."""

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    for contour in contours:
        contour = contour.reshape(-1, 2)

        if len(contour) < 2:
            continue

        ax.plot(
            contour[:, 0],
            contour[:, 1],
            color="lime",
            linewidth=0.8
        )


def intensity_shift(image, shift):
    """
    Shift grayscale intensity with clipping to [0, 255].
    """

    shifted = image.astype(np.int16) + shift

    return np.clip(
        shifted, 0, 255
    ).astype(np.uint8)


def create_augmentations(image, mask=None):

    # Original
    original = image.copy()

    # 90 degree clockwise rotation
    rotated = cv2.rotate(
        image,
        cv2.ROTATE_90_CLOCKWISE
    )

    # Horizontal flip
    flipped = cv2.flip(image, 1)

    # Intensity shifts
    plus_12 = intensity_shift(image, 12)
    minus_12 = intensity_shift(image, -12)

    if mask is not None:

        rotated_mask = cv2.rotate(
            mask,
            cv2.ROTATE_90_CLOCKWISE
        )

        flipped_mask = cv2.flip(mask, 1)

    else:
        rotated_mask = None
        flipped_mask = None

    augmentations = [
        ("Original", original, mask),
        ("Rotation 90°", rotated, rotated_mask),
        ("Horizontal Flip", flipped, flipped_mask),
        ("Intensity +12", plus_12, mask),
        ("Intensity -12", minus_12, mask)
    ]

    return augmentations


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--folder", default="")
    parser.add_argument("--data_root", default="")
    parser.add_argument("--out", default="augmentation_out")

    args = parser.parse_args()

    paths = [Path(p) for p in args.images]

    if not paths and args.folder:
        paths = sorted(
            p for p in Path(args.folder).iterdir()
            if p.suffix.lower() in (
                ".jpg", ".jpeg", ".png"
            )
        )

    paths = paths[:3]

    if not paths:
        raise SystemExit(
            "Provide --images or --folder"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    annotations = get_annotations(args.data_root)

    n = len(paths)

    fig, axes = plt.subplots(
        n,
        5,
        figsize=(22, 4.5 * n),
        squeeze=False
    )

    for row, path in enumerate(paths):

        image = load_gray(path)

        anns = annotations.get(path.name, [])

        if anns:
            mask = rasterize_instances(
                anns,
                *image.shape
            )
        else:
            mask = None

        augmentations = create_augmentations(
            image,
            mask
        )

        for col, (title, aug_image, aug_mask) in enumerate(
            augmentations
        ):

            ax = axes[row, col]

            ax.imshow(
                aug_image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            if aug_mask is not None:
                draw_annotations(
                    ax,
                    aug_mask > 0
                )

            ax.set_title(
                title,
                fontsize=11
            )

            ax.axis("off")

            if col == 0:
                ax.set_ylabel(
                    path.name,
                    fontsize=9
                )

        print(
            f"{path.name}: "
            f"shape={image.shape}, "
            f"annotations={len(anns)}"
        )

    fig.suptitle(
        "Solar Filament Segmentation: Data Augmentation",
        fontsize=16
    )

    fig.tight_layout()

    output_path = out / "augmentation_comparison.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()

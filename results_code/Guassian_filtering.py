
"""
gaussian_compare.py

Compare original images with Gaussian-filtered images,
keeping the same ground-truth filament annotations.

Output:
    gaussian_comparison.png

Layout:
    Rows = 3 images
    Col 1 = Original + annotations
    Col 2 = Gaussian filtered + annotations

Usage:
    python gaussian_compare.py \
        --folder path/to/train_images \
        --data_root path/to/MAGFiLO_1.0_Kaggle_2026

    python gaussian_compare.py \
        --images a.jpeg b.jpeg c.jpeg \
        --data_root path/to/MAGFiLO_1.0_Kaggle_2026

    python gaussian_compare.py \
        --folder path/to/train_images \
        --data_root path/to/MAGFiLO_1.0_Kaggle_2026 \
        --sigma 2.0 --kernel 7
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
        result[info["file_name"]] = annotations_by_image.get(
            image_id, []
        )

    return result


def draw_annotations(ax, mask, color="lime"):
    """
    Draw filament boundaries without modifying the image.
    """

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
            color=color,
            linewidth=0.8
        )


def apply_gaussian(image, kernel_size=7, sigma=2.0):
    """
    Apply Gaussian smoothing.
    """

    filtered = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma
    )

    return filtered


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--folder", default="")
    parser.add_argument("--data_root", default="")
    parser.add_argument("--out", default="gaussian_out")

    parser.add_argument("--kernel", type=int, default=7)
    parser.add_argument("--sigma", type=float, default=2.0)

    args = parser.parse_args()

    if args.kernel <= 0 or args.kernel % 2 == 0:
        parser.error("--kernel must be a positive odd integer")

    if args.sigma < 0:
        parser.error("--sigma must be nonnegative")

    paths = [Path(p) for p in args.images]

    if not paths and args.folder:
        paths = sorted(
            p for p in Path(args.folder).iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

    paths = paths[:3]

    if not paths:
        raise SystemExit("Provide --images or --folder")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    annotations = get_annotations(args.data_root)

    n = len(paths)

    fig, axes = plt.subplots(
        n,
        2,
        figsize=(12, 5 * n),
        squeeze=False
    )

    for row, path in enumerate(paths):

        image = load_gray(path)

        gaussian = apply_gaussian(
            image,
            kernel_size=args.kernel,
            sigma=args.sigma
        )

        anns = annotations.get(path.name, [])

        mask = None

        if anns:
            mask = rasterize_instances(
                anns,
                *image.shape
            )

        # Original image
        axes[row, 0].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, 0].set_title(
            f"{path.name}\nOriginal + Ground Truth",
            fontsize=11
        )

        # Gaussian-filtered image
        axes[row, 1].imshow(
            gaussian,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, 1].set_title(
            f"Gaussian Filter + Ground Truth\n"
            f"Kernel={args.kernel}, Sigma={args.sigma}",
            fontsize=11
        )

        # Same ground truth on both
        if mask is not None:
            for col in range(2):
                draw_annotations(
                    axes[row, col],
                    mask > 0,
                    color="lime"
                )

        for col in range(2):
            axes[row, col].axis("off")

        print(
            f"{path.name}: "
            f"shape={image.shape}, "
            f"annotations={len(anns)}"
        )

    fig.tight_layout()

    output_path = out / "gaussian_comparison.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()

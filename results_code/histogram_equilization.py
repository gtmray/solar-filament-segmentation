"""
preprocess_compare.py - ORIGINAL vs the preprocessing the Attention U-Net actually receives.

The U-Net input (common.make_input) has 2 channels:
    ch0  normalised intensity      (pixel/255 - 0.5) / 0.25
    ch1  local contrast            (pixel - blur_sigma20) / local_std, clipped, scaled to [-1, 1]
                                   -> dark filaments become strongly negative
CLAHE is shown only as a reference (it is NOT used in the pipeline).

Usage
    python preprocess_compare.py --folder path/to/train_images
    python preprocess_compare.py --images a.jpeg b.jpeg c.jpeg --data_root path/to/MAGFiLO_1.0_Kaggle_2026

If annotations are found (--data_root), the zoom figure outlines the real filaments in green.

Outputs (in --out):
    preprocess_full.png   rows = images, cols = original | ch0 | ch1 (local contrast)
    preprocess_zoom.png   rows = filaments, cols = original | ch0 | ch1 | CLAHE (reference) + histograms
"""
import argparse, json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import make_input, locate_dataset, rasterize_instances


def load_gray(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(p)
    return im


def get_annotations(data_root):
    try:
        P = locate_dataset(data_root)
    except FileNotFoundError:
        return {}
    d = json.load(open(P["ann"]))
    imgs = {i["id"]: i for i in d["images"]}; by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    out = {}
    for iid, im in imgs.items():
        out.setdefault(im["file_name"], []).extend(by.get(iid, []))
    return out, {im["file_name"]: (im["height"], im["width"]) for im in imgs.values()}


def crop(arr, cy, cx, s):
    h, w = arr.shape[-2:]
    y0 = int(np.clip(cy - s // 2, 0, h - s)); x0 = int(np.clip(cx - s // 2, 0, w - s))
    return arr[..., y0:y0 + s, x0:x0 + s], y0, x0


def outline(ax, mask, y0, x0, s, color="lime"):
    for c in cv2.findContours(mask[y0:y0 + s, x0:x0 + s].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        c = c.reshape(-1, 2)
        ax.plot(c[:, 0], c[:, 1], color=color, lw=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--folder", default="")
    ap.add_argument("--data_root", default="")
    ap.add_argument("--out", default="preprocess_out")
    ap.add_argument("--zoom", type=int, default=200)
    a = ap.parse_args()

    paths = [Path(p) for p in a.images]
    if not paths and a.folder:
        paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    paths = paths[:3]
    if not paths:
        raise SystemExit("give --images <files> or --folder <dir>")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ann = get_annotations(a.data_root)
    ann, shapes = ann if ann else ({}, {})

    imgs = [load_gray(p) for p in paths]
    feats = [make_input(i) for i in imgs]                     # (2, H, W)

    # ---- figure 1: full image ----
    n = len(paths)
    fig, ax = plt.subplots(n, 3, figsize=(15, 5 * n)); ax = np.atleast_2d(ax)
    titles = ["original (gray, 0-255)", "ch0: normalised intensity", "ch1: local contrast (U-Net input)"]
    for r, (p, im, f) in enumerate(zip(paths, imgs, feats)):
        for c, (data, kw) in enumerate(((im, dict(vmin=0, vmax=255)), (f[0], dict(vmin=-2, vmax=2)), (f[1], dict(vmin=-1, vmax=1)))):
            ax[r, c].imshow(data, cmap="gray", **kw); ax[r, c].axis("off")
            ax[r, c].set_title((p.name + "\n" if c == 0 else "") + titles[c], fontsize=10)
    fig.tight_layout(); fig.savefig(out / "preprocess_full.png", dpi=100); plt.close(fig)

    # ---- figure 2: zoom on real filaments (or on the strongest dark feature if no annotations) ----
    rows = []
    for p, im, f in zip(paths, imgs, feats):
        anns = ann.get(p.name, [])
        gt = rasterize_instances(anns, *im.shape) if anns else None
        if anns:
            sel = sorted(anns, key=lambda t: t["area"])
            picks = [sel[len(sel) // 4]] if len(sel) < 3 else [sel[len(sel) // 4], sel[len(sel) // 2]]
            for t in picks:                                        # a smaller and a medium filament
                bx, by_, bw, bh = t["bbox"]; rows.append((p, im, f, gt, int(by_ + bh / 2), int(bx + bw / 2)))
        else:
            cy, cx = np.unravel_index(np.argmin(np.where(np.abs(np.arange(im.shape[0])[:, None] - im.shape[0] / 2) < im.shape[0] * .3, f[1], 9)), im.shape)
            rows.append((p, im, f, None, int(cy), int(cx)))
    s = a.zoom
    fig, ax = plt.subplots(len(rows), 5, figsize=(17, 3.5 * len(rows)), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.1])); ax = np.atleast_2d(ax)
    cl_titles = ["original", "ch0: normalised intensity", "ch1: local contrast", "CLAHE (reference only)", "gray-level histogram of the crop"]
    for r, (p, im, f, gt, cy, cx) in enumerate(rows):
        o, y0, x0 = crop(im, cy, cx, s); c0, _, _ = crop(f[0], cy, cx, s); c1, _, _ = crop(f[1], cy, cx, s)
        cl = cv2.createCLAHE(3.0, (8, 8)).apply(im)[y0:y0 + s, x0:x0 + s]
        for c, (data, kw) in enumerate(((o, dict(vmin=0, vmax=255)), (c0, dict(vmin=-2, vmax=2)), (c1, dict(vmin=-1, vmax=1)), (cl, dict(vmin=0, vmax=255)))):
            ax[r, c].imshow(data, cmap="gray", **kw); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if gt is not None and c in (0, 2): outline(ax[r, c], gt > 0, y0, x0, s)
            if r == 0: ax[r, c].set_title(cl_titles[c], fontsize=10)
        ax[r, 0].set_ylabel(f"{p.stem}\n(x={x0}, y={y0})", fontsize=8)
        ax[r, 4].hist(o.ravel(), bins=64, color="navy", alpha=.7); ax[r, 4].set_yticks([])
        if r == 0: ax[r, 4].set_title(cl_titles[4], fontsize=10)
    fig.suptitle("Zoom on annotated filaments (green = ground truth outline)" if ann else "Zoom (no annotations found)", y=1.0)
    fig.tight_layout(); fig.savefig(out / "preprocess_zoom.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    print("saved:", out / "preprocess_full.png", "|", out / "preprocess_zoom.png")


if __name__ == "__main__":
    main()
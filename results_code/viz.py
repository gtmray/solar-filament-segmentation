"""
viz.py  -  all figures (matplotlib + cv2, no torch)

  plot_curves        training / validation curves (YOLO + Attention-UNet)
  triplet            [ original | model | residual ]  for one image
  small_detail_fig   zoomed crops that prove tiny / thin filaments are segmented
  bucket_fig         detection rate by filament size + thin-structure recall
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import SIZE_LABELS, ensure

COL = dict(gt=(0, 255, 0), yolo=(255, 200, 0), unet=(0, 220, 255), fused=(255, 40, 40))   # RGB


# ----------------------------------------------------------------------------
# 1) training / validation curves
# ----------------------------------------------------------------------------
def plot_curves(out):
    import pandas as pd
    out = Path(out); fig, ax = plt.subplots(2, 3, figsize=(17, 9))

    csv = out / "yolo" / "run" / "results.csv"
    if csv.exists():
        d = pd.read_csv(csv); d.columns = [c.strip() for c in d.columns]; e = d["epoch"]
        for c, a in (("train/seg_loss", ax[0, 0]), ("train/box_loss", ax[0, 0])):
            if c in d: a.plot(e, d[c], label=c.replace("train/", "train "))
        for c in ("val/seg_loss", "val/box_loss"):
            if c in d: ax[0, 0].plot(e, d[c], "--", label=c.replace("val/", "val "))
        ax[0, 0].set(title="YOLO-seg loss (train vs validation)", xlabel="epoch"); ax[0, 0].legend()
        for c in ("metrics/mAP50(M)", "metrics/mAP50-95(M)", "metrics/precision(M)", "metrics/recall(M)"):
            if c in d: ax[0, 1].plot(e, d[c], label=c.replace("metrics/", "val "))
        ax[0, 1].set(title="YOLO-seg validation metrics (mask)", xlabel="epoch"); ax[0, 1].legend()
    ax[0, 2].axis("off")
    ax[0, 2].text(0.02, 0.5, "Kaggle test labels are hidden:\nthe validation split (held-out by day)\n"
                  "is the 'test graph'. Final leaderboard\nscore comes from the public / private test set.",
                  fontsize=12, va="center")

    h = out / "unet" / "history.json"
    if h.exists():
        H = json.load(open(h)); e = [r["epoch"] for r in H]
        ax[1, 0].plot(e, [r["train_loss"] for r in H], label="train"); ax[1, 0].plot(e, [r["val_loss"] for r in H], "--", label="validation")
        ax[1, 0].set(title="Attention U-Net loss", xlabel="epoch"); ax[1, 0].legend()
        ax[1, 1].plot(e, [r["train_iou"] for r in H], label="train (crops)"); ax[1, 1].plot(e, [r["val_iou"] for r in H], "--", label="validation (crops)")
        fe = [r["epoch"] for r in H if "val_full_iou" in r]
        ax[1, 1].plot(fe, [r["val_full_iou"] for r in H if "val_full_iou" in r], "o-", label="validation (full 2048² image)")
        ax[1, 1].set(title="Attention U-Net IoU", xlabel="epoch"); ax[1, 1].legend()
        ax[1, 2].plot(fe, [r["val_full_f1"] for r in H if "val_full_f1" in r], "o-", color="C3")
        ax[1, 2].set(title="U-Net full-image validation Dice/F1", xlabel="epoch")
    for a in ax.ravel(): a.grid(alpha=.3)
    fig.tight_layout(); p = out / "training_curves.png"; fig.savefig(p, dpi=140); plt.close(fig); return p


# ----------------------------------------------------------------------------
# 2) original | model | residual  for the whole image
# ----------------------------------------------------------------------------
def _txt(im, s, y=28, scale=0.9):
    cv2.putText(im, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _gray3(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def _grow(m, k=3):
    return cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0       # display-only thickening


def triplet(img, pred_inst, gt_inst=None, yolo_inst=None, title="", S=1024):
    """[original | model prediction | residual]. residual = prediction vs ground truth
    (green TP, red = missed (FN), blue = false alarm (FP)); without ground truth it shows the
    YOLO-vs-fused disagreement instead."""
    pm = pred_inst > 0
    base = _gray3(img)
    a = base.copy()
    b = base.copy(); b[_grow(pm)] = (255, 40, 40)
    c = (base * 0.55).astype(np.uint8)
    if gt_inst is not None:
        g = gt_inst > 0
        c[_grow(~g & pm)] = (0, 90, 255); c[_grow(g & pm)] = (0, 255, 0); c[_grow(g & ~pm)] = (255, 0, 0)   # TP drawn over FP rim
        tp, fp, fn = (g & pm).sum(), (~g & pm).sum(), (g & ~pm).sum()
        info = f"IoU {tp / max(tp + fp + fn, 1):.3f}  FN {fn}  FP {fp}"
        lab = ["original", f"model ({int(pred_inst.max())} filaments)", "residual vs GT: green=TP red=missed blue=false"]
    else:
        y = (yolo_inst > 0) if yolo_inst is not None else np.zeros_like(pm)
        c[_grow(~y & pm)] = (0, 220, 255); c[_grow(y & ~pm)] = (255, 0, 255); c[_grow(y & pm)] = (0, 255, 0)
        info = ""
        lab = ["original", f"model ({int(pred_inst.max())} filaments)", "residual: green=both magenta=YOLO only cyan=U-Net only"]
    ims = []
    for im, l in zip((a, b, c), lab):
        im = cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA); _txt(im, l, 28, 0.7); ims.append(im)
    _txt(ims[0], title, 60, 0.7)
    if info: _txt(ims[2], info, 60, 0.7)
    return np.hstack(ims)


# ----------------------------------------------------------------------------
# 3) small-detail evidence
# ----------------------------------------------------------------------------
def _clahe(img):
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(img)


def _draw(crop_rgb, mask, color, up):
    m = cv2.resize(mask.astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(crop_rgb, cs, -1, color, 1, cv2.LINE_AA)


def _iou(a, b):
    u = (a | b).sum(); return (a & b).sum() / u if u else float("nan")


def pick_small_instances(gt_inst, k_small=5, k_thin=4, min_area=30):
    """Return [(label_id, area, mean_width)] of the smallest and the thinnest filaments in one image."""
    from skimage.morphology import skeletonize
    rows = []
    for k in np.unique(gt_inst)[1:]:
        m = gt_inst == k; a = int(m.sum())
        if a < min_area: continue
        ys, xs = np.where(m); sl = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        L = max(int(skeletonize(sl).sum()), 1); rows.append((int(k), a, a / L))
    small = sorted(rows, key=lambda r: r[1])[:k_small]
    thin = sorted([r for r in rows if r not in small], key=lambda r: r[2])[:k_thin]
    return small + thin


def crop_box(mask_k, shape, half=48):
    ys, xs = np.where(mask_k); cy, cx = int(ys.mean()), int(xs.mean()); H, W = shape
    y0 = int(np.clip(cy - half, 0, H - 2 * half)); x0 = int(np.clip(cx - half, 0, W - 2 * half))
    return y0, y0 + 2 * half, x0, x0 + 2 * half


def small_detail_fig(samples, path, up=5):
    """samples: dicts(img, gt, yolo, unet, fused, name, area, width) with bool masks (full image)."""
    n = len(samples); cols = ["raw (contrast enhanced)", "ground truth", "YOLO", "Attention U-Net", "fused (final)"]
    fig, ax = plt.subplots(n, 5, figsize=(14, 2.8 * n))
    ax = np.atleast_2d(ax)
    for r, s in enumerate(samples):
        m = s["gt"]; y0, y1, x0, x1 = crop_box(m, m.shape)
        raw = cv2.resize(_clahe(s["img"][y0:y1, x0:x1]), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        ax[r, 0].imshow(raw, cmap="gray")
        ax[r, 0].set_ylabel(f"{s['name'][:14]}\narea {s['area']}px\nwidth≈{s['width']:.1f}px", fontsize=8)
        for c, key in ((1, "gt"), (2, "yolo"), (3, "unet"), (4, "fused")):
            rgb = _gray3(raw)
            if key != "gt": _draw(rgb, s["gt"][y0:y1, x0:x1], COL["gt"], up)
            _draw(rgb, s[key][y0:y1, x0:x1], COL["gt" if key == "gt" else key], up)
            ax[r, c].imshow(rgb)
            if key != "gt":
                ax[r, c].set_xlabel(f"IoU {_iou(s[key][y0:y1, x0:x1], s['gt'][y0:y1, x0:x1]):.2f}", fontsize=9)
        for c in range(5):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0: ax[r, c].set_title(cols[c], fontsize=10)
    fig.suptitle("Smallest and thinnest filaments (green outline = ground truth, 5x zoom)", y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def small_detail_fig_test(samples, path, up=5):
    """No ground truth on test images: show smallest *predicted* filaments."""
    n = len(samples); fig, ax = plt.subplots(n, 4, figsize=(11, 2.8 * n)); ax = np.atleast_2d(ax)
    cols = ["raw (contrast enhanced)", "YOLO", "Attention U-Net prob.", "fused (final)"]
    for r, s in enumerate(samples):
        y0, y1, x0, x1 = crop_box(s["fused"], s["fused"].shape)
        raw = cv2.resize(_clahe(s["img"][y0:y1, x0:x1]), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        ax[r, 0].imshow(raw, cmap="gray"); ax[r, 0].set_ylabel(f"{s['name'][:14]}\narea {s['area']}px", fontsize=8)
        rgb = _gray3(raw); _draw(rgb, s["yolo"][y0:y1, x0:x1], COL["yolo"], up); ax[r, 1].imshow(rgb)
        ax[r, 2].imshow(cv2.resize(s["p"][y0:y1, x0:x1], None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST), cmap="magma", vmin=0, vmax=1)
        rgb = _gray3(raw); _draw(rgb, s["fused"][y0:y1, x0:x1], COL["fused"], up); ax[r, 3].imshow(rgb)
        for c in range(4):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0: ax[r, c].set_title(cols[c], fontsize=10)
    fig.suptitle("Smallest predicted filaments on TEST images (5x zoom)", y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def bucket_fig(summ: dict, path):
    """summ = {'YOLO': summary, 'Attention U-Net': summary, 'Fused': summary}"""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); w = 0.26; x = np.arange(len(SIZE_LABELS))
    for i, (name, s) in enumerate(summ.items()):
        v = [s[f"detected[{l}]"] for l in SIZE_LABELS]
        b = ax[0].bar(x + (i - 1) * w, v, w, label=name)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{l}\n(n={list(summ.values())[0][f'n[{l}]']})" for l in SIZE_LABELS])
    ax[0].set(ylim=(0, 1.05), ylabel="fraction of filaments detected (>=50% pixels covered)", title="Detection rate by filament size")
    ax[0].legend()
    keys = ["thin_pixel_recall", "skeleton_recall", "boundary_f1", "clDice"]
    for i, (name, s) in enumerate(summ.items()):
        ax[1].bar(np.arange(len(keys)) + (i - 1) * w, [s.get(k, 0) for k in keys], w, label=name)
    ax[1].set_xticks(np.arange(len(keys))); ax[1].set_xticklabels(["thin-part\npixel recall", "skeleton\nrecall", "boundary F1\n(2px tol.)", "clDice"])
    ax[1].set(ylim=(0, 1.05), title="Fine-structure metrics"); ax[1].legend()
    for a in ax: a.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def test_summary_fig(stats, path):
    """stats: list of (n_filaments, [areas]) per test image."""
    n = [s[0] for s in stats]; areas = np.concatenate([s[1] for s in stats]) if stats else np.zeros(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(n, bins=range(0, max(n + [1]) + 2)); ax[0].set(title="Predicted filaments per test image", xlabel="count")
    if len(areas): ax[1].hist(np.log10(areas + 1), bins=30); ax[1].set(title="Predicted filament area", xlabel="log10(pixels)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
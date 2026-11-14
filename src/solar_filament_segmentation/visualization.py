"""Evaluation distributions and qualitative instance overlays."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .config import CFG
from .evaluation import gt_label_map, summarize
from .inference import finalize
from .preprocessing import load_gray

# %% [markdown] — notebook cell 19
# ### 4.1 Plots and qualitative overlays
# `plot_evaluation` produces exactly the distributions the rubric asks for; `show_predictions` draws ground truth and prediction contours side by side on the H-alpha image.

# %% Notebook cell 20
def plot_evaluation(res, title=""):
    pi, M, GR, PR = res["per_image"], res["matches"], res["gt_rel"], res["pred_rel"]
    s = summarize(res)
    fig, ax = plt.subplots(2, 4, figsize=(21, 9))
    sns.histplot(pi.pq.dropna(), bins=20, ax=ax[0, 0], color="C0"); ax[0, 0].set(title=f"Per-image PQ (dataset PQ = {s['PQ']:.3f})", xlabel="PQ")
    sns.histplot(pi.dice_sem.dropna(), bins=20, ax=ax[0, 1], color="C1"); ax[0, 1].set(title=f"Image-level Dice (mean {s['mean_dice_image']:.3f})", xlabel="Dice")
    sns.histplot(pi.iou_sem.dropna(), bins=20, ax=ax[0, 2], color="C2"); ax[0, 2].set(title=f"Image-level IoU (mean {s['mean_iou_image']:.3f})", xlabel="IoU")
    ax[0, 3].bar(["SQ", "RQ", "PQ", "Precision", "Recall"], [s["SQ"], s["RQ"], s["PQ"], s["precision"], s["recall"]], color=["C3", "C4", "C0", "C5", "C6"])
    ax[0, 3].set(ylim=(0, 1), title="Dataset-level PQ decomposition")
    if len(M):
        sns.histplot(M.dice, bins=20, ax=ax[1, 0], color="C1"); ax[1, 0].set(title=f"Matched filaments – Dice (mean {M.dice.mean():.3f})")
        sns.histplot(M.iou, bins=20, ax=ax[1, 1], color="C2"); ax[1, 1].set(title=f"Matched filaments – IoU (mean {M.iou.mean():.3f})")
    for a, df, col, ttl in [(ax[1, 2], GR, "n_related_pred", "GT filament -> # related predictions\n(0 missed, 1 one-to-one, >=2 one-to-many / split)"),
                            (ax[1, 3], PR, "n_related_gt", "Prediction -> # related GT filaments\n(0 false alarm, 1 one-to-one, >=2 many-to-one / merge)")]:
        if len(df):
            c = df[col].clip(upper=4).value_counts().reindex(range(5), fill_value=0)
            a.bar(["0", "1", "2", "3", ">=4"], c.values, color=["#c44", "#4a4", "#e90", "#e60", "#c00"])
            for i, v in enumerate(c.values): a.text(i, v, f"{v/c.sum():.0%}", ha="center", va="bottom")
            a.set_title(ttl, fontsize=10)
    plt.suptitle(title); plt.tight_layout(); plt.show()
    if len(GR):
        print(f"one-to-many (split) GT filaments : {(GR.n_related_pred>=2).mean():.1%} | missed GT filaments: {(GR.n_related_pred==0).mean():.1%}")
    if len(PR):
        print(f"many-to-one (merge) predictions  : {(PR.n_related_gt>=2).mean():.1%} | false-alarm predictions: {(PR.n_related_gt==0).mean():.1%}")

_PAL = np.random.default_rng(3).uniform(0.25, 1.0, (70000, 3)).astype(np.float32); _PAL[0] = 0

def overlay(im, lab, alpha=0.30):
    # image with translucent coloured instances and bright instance boundaries
    rgb = np.dstack([im] * 3).astype(np.float32) / 255.0
    col = _PAL[lab % len(_PAL)] * (lab > 0)[..., None]
    out = rgb * (1 - alpha * (lab > 0)[..., None]) + alpha * col
    edge = cv2.morphologyEx(lab.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edge] = _PAL[lab[edge] % len(_PAL)]
    return np.clip(out, 0, 1)

def crop_to_disk(arrs, disk, pad=1.03):
    x0, x1 = int(max(disk["cx"] - disk["r"] * pad, 0)), int(disk["cx"] + disk["r"] * pad)
    y0, y1 = int(max(disk["cy"] - disk["r"] * pad, 0)), int(disk["cy"] + disk["r"] * pad)
    return [a[y0:y1, x0:x1] for a in arrs]

def show_predictions(preds, obs_list, GT, paths, n=3, thr=None, cfg=CFG, seed=0):
    r = np.random.default_rng(seed); pick = list(r.choice(obs_list, min(n, len(obs_list)), replace=False))
    fig, ax = plt.subplots(len(pick), 3, figsize=(18, 6 * len(pick)), squeeze=False)
    for i, obs in enumerate(pick):
        im = load_gray(paths[obs]); lab, sc, disk = preds[obs]; pr, _ = finalize(lab, sc, disk, cfg, thr)
        iid = GT["sets"][obs][0]; g = gt_label_map(GT, iid) if iid in GT["polys"] else None
        a_im, a_pr = crop_to_disk([im, pr], disk); a_g = crop_to_disk([g], disk)[0] if g is not None else None
        ax[i, 0].imshow(a_im, cmap="gray"); ax[i, 0].set_title(obs, fontsize=9)
        ax[i, 1].imshow(overlay(a_im, a_g) if a_g is not None else a_im); ax[i, 1].set_title(f"ground truth ({0 if g is None else g.max()} filaments)")
        ax[i, 2].imshow(overlay(a_im, a_pr)); ax[i, 2].set_title(f"Mask R-CNN ({pr.max()} filaments)")
        for a in ax[i]: a.axis("off")
    plt.tight_layout(); plt.show()

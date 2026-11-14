"""Run the notebook workflow in its original order.

From the repository root:
    PYTHONPATH=src .venv/bin/python -m solar_filament_segmentation

The notebook's MAGFILO_ROOT and FIL_SMOKE environment variables are preserved.
Set TRAIN and CKPT in training.py as described in the original notebook.
"""

# %% [markdown] — notebook cell 0
# # Solar Filament Segmentation 2026 — Mask R-CNN (training, evaluation, test inference)
#
# **Continuation of** `solar_filament_eda_preprocessing.ipynb`. It re-uses the decisions taken there: single-channel grayscale input, disk-aware normalisation, positive-biased 1024² crops, rotation/scale/photometric augmentation with nearest-neighbour masks, and the **leakage-free folds** (`folds.csv`, grouped by observation day). The notebook is self-contained: if `folds.csv` is missing it rebuilds equivalent folds.
#
# ## Pipeline at a glance
#
# ```
# GONG H-alpha JPEG (2048², 8-bit gray)
#    │  load 1 channel → solar-disk detection → normalisation inside disk (percentile | gaussian bg-subtraction)
#    ▼
# TRAINING                                           INFERENCE (full frame)
#  random annotator set of an observation             1024² tiles, stride 768 (overlap)
#  positive-biased 1.5×crop window                    │
#  rotate ±180° / scale 0.9–1.1 / flip  ───►  crop    ▼
#  photometric (contrast, noise, JPEG)                Mask R-CNN  →  instances per tile (score ≥ 0.3)
#    │                                                │
#    ▼                                                ▼
#  Mask R-CNN (ResNet-50-FPN v2)                      tile merging (score-ordered, fragment fusion)
#    RPN → RoIAlign → box head + mask head            │
#    loss = RPN(obj,box) + box(cls,reg) + mask(BCE)   ▼
#                                                     post-processing: score threshold, remove tiny/off-disk instances
#                                                     │
#                                                     ▼
#                                                     label map → PQ / Dice / IoU / one-to-many analysis,  RLE export
# ```
#
# ## Why Mask R-CNN for this problem
# * Solar filaments are **separate objects** that annotators outline one by one → instance segmentation gives the per-filament polygons the ground truth contains.
# * **Backbone**: ResNet-50 + FPN (v2: GroupNorm-free but with BatchNorm in heads, trained with a stronger recipe by torchvision). The FPN has 5 scales, so both short blobs and 500-px ribbons are covered.
# * **RPN** proposes boxes, **RoIAlign** crops a 28×28 feature window per proposal (we raise the usual 14×14 → 28×28 so the predicted mask is 56×56 instead of 28×28: thin, long filaments need the extra resolution), **mask head** = 4 convs + deconv → per-pixel sigmoid.
# * **Known limitations (documented honestly):** (i) an elongated, diagonal filament has a huge, mostly empty bounding box and a fixed 56×56 mask → boundaries are coarse; (ii) the 1-class setting ignores Left/Right chirality; (iii) tile borders can cut long filaments – handled by the merge step below.
#
# ## Evaluation (competition rubric)
# The judged metrics are **Panoptic Quality (PQ)** (leaderboard) plus the *distributions* of Dice and IoU and the *one-to-many / many-to-one* relations between ground-truth and predicted filaments. All are implemented below on **label maps** at the original 2048² resolution.
#
# > ⚠️ **Test images have no ground truth** (it is hidden on Kaggle), so a *score on the test examples* can only come from the leaderboard. In this notebook the model is therefore (1) **scored on a held-out validation fold** with the full rubric, and (2) run on the **test images** to produce visual predictions, prediction statistics and a submission file. If ground truth for test images ever becomes available as a COCO JSON, one call (`evaluate(...)` with `load_gt(path)`) scores it.
# >
# > I could not read the Kaggle "Leaderboard Ranking" section, so PQ is implemented in its standard form (Kirillov et al. 2019: matches need IoU > 0.5, `PQ = SQ × RQ`), and the submission export (COCO-RLE JSON + CSV) is a reasonable default. **Check both against the competition page** before submitting.

def main():
    # Imports are staged to retain the notebook's setup and execution order.
    from .config import CFG, DEVICE, np, plt, torch
    from .data_preparation import GT, train_obs, train_paths
    from .preprocessing import detect_disk, load_gray, prepare_image

    # %% Notebook cell 10
    # quick look: raw vs prepared
    o = train_obs[0]; im = load_gray(train_paths[o]); d = detect_disk(im)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5)); ax[0].imshow(im, cmap="gray"); ax[0].set_title("raw")
    ax[1].imshow(prepare_image(im, d), cmap="gray"); ax[1].set_title(f"prepared ({CFG.norm})")
    for a in ax: a.axis("off")
    plt.show()

    from .dataset import FilamentTrainDataset

    # %% Notebook cell 12
    ds_demo = FilamentTrainDataset(train_obs, GT, train_paths, CFG, length=64)
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    for k, a in enumerate(ax.ravel()):
        img, tg = ds_demo[k]
        a.imshow(img[0], cmap="gray", vmin=0, vmax=1)
        for m in tg["masks"].numpy(): a.contour(m, [0.5], colors="r", linewidths=.8)
        a.set_title(f"{len(tg['boxes'])} instances", fontsize=9); a.axis("off")
    plt.suptitle("Augmented training crops with instance contours"); plt.tight_layout(); plt.show()

    from .model import build_model

    # %% Notebook cell 14
    model = build_model().to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters()); n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_par/1e6:.1f} M (trainable {n_tr/1e6:.1f} M)")
    model.eval()
    with torch.no_grad():
        out = model([torch.rand(3, CFG.crop, CFG.crop, device=DEVICE)])[0]
    print({k: tuple(v.shape) for k, v in out.items()}, "  <- masks are (N,1,H,W) probabilities")

    from .evaluation import score_image

    # %% Notebook cell 18
    # ---- unit tests of the metric code on a toy example (a perfect, a split and a merged prediction)
    g = np.zeros((100, 100), np.int32); g[10:30, 10:50] = 1; g[60:80, 10:50] = 2
    r_perfect = g.copy()
    r_split = g.copy(); r_split[10:30, 30:50] = 3                       # GT 1 is cut into two predictions
    r_merge = np.zeros_like(g); r_merge[10:80, 10:50] = 1               # both GT filaments merged into one prediction
    for nm, pr in [("perfect", r_perfect), ("split", r_split), ("merged", r_merge)]:
        img, m, gr, prr = score_image(g, pr, np.ones(int(pr.max())))
        print(f"{nm:8s} PQ={img['pq']:.2f} TP={img['tp']} FP={img['fp']} FN={img['fn']} | GT related preds={gr.n_related_pred.tolist()} | pred related GT={prr.n_related_gt.tolist()}")

    from . import visualization
    from .training import CKPT, TRAIN, train_model

    # %% Notebook cell 23
    if TRAIN:
        hist, val_hist = train_model(model)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        hist.drop(columns="epoch").plot(ax=ax[0], x=None); ax[0].set(title="training losses per epoch", xlabel="epoch")
        ax[1].plot(val_hist.epoch, val_hist.PQ, "o-", label="PQ"); ax[1].plot(val_hist.epoch, val_hist.SQ, "s--", label="SQ"); ax[1].plot(val_hist.epoch, val_hist.RQ, "^--", label="RQ")
        ax[1].legend(); ax[1].set(title="validation (subset)", xlabel="epoch"); plt.tight_layout(); plt.show()

    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); model.to(DEVICE).eval()
    print(f"loaded checkpoint from epoch {ck['epoch']} (val PQ {ck['val_pq']:.3f})")

    # Run the remaining notebook sections using the same model and shared CFG.
    from .validation import run_validation

    run_validation(model)

    from .test_inference import run_test_inference

    run_test_inference(model)


# %% [markdown] — notebook cell 34
# ## 8. Summary and next steps
#
# **What was built**
# * A complete, modular pipeline: *disk-aware preprocessing → filament-aware crop sampler with synchronised augmentation → Mask R-CNN (R50-FPN v2, 56×56 masks) → tiled full-frame inference with border-fusion → threshold/size/disk post-processing → label maps*.
# * An evaluation module covering the rubric: **PQ (SQ·RQ)**, per-image and per-filament **Dice / IoU distributions**, **one-to-many / many-to-one** relation statistics, a threshold sweep and a size-stratified recall table — all unit-tested on a toy example.
#
# **Interpreting the numbers**
# * Annotators themselves agree with κ ≈ 0.66 (see EDA), so PQ/Dice values are bounded well below 1; compare with the human–human agreement measured in the EDA notebook.
# * High *split rate* ⇒ lower `low_thr`/merge fusion or train longer; high *merge rate* ⇒ the mask head is too coarse for nearby filaments (raise `mask_res`, use larger crops); low recall on the smallest quintile ⇒ add smaller anchors or train at higher resolution.
#
# **Ideas to improve**
# 1. Train all 5 folds and ensemble (or average the masks over test-time rotations/flips).
# 2. Replace the box-based mask head by a higher-resolution one (PointRend / Mask2Former) – the biggest structural weakness of Mask R-CNN on long thin ribbons.
# 3. 4-class training (`Left` / `Right` / …) and chirality-aware flips.
# 4. Use spines as an auxiliary target (centre-line regression) to cut split/merge errors.
# 5. Compare normalisations (`raw`, `percentile`, `gauss_bg`) with the same fold, as recommended in the EDA notebook.

if __name__ == "__main__":
    main()

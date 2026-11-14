"""Ground-truth rasterisation, PQ, Dice, IoU, and split/merge metrics."""

import cv2
import numpy as np
import pandas as pd

from .config import CFG
from .inference import finalize

# %% [markdown] — notebook cell 17
# ## 4. Evaluation toolkit (rubric: PQ, Dice / IoU distributions, one-to-many & many-to-one)
#
# All metrics work on **label maps at 2048²**; ground truth polygons are rasterised with the same function. When an observation has several annotator sets, the prediction is computed once and scored against **each set separately** (the task statement says to treat them as different images).
#
# **Overlap table.** For label maps `G` (ground truth, n_g instances) and `P` (prediction, n_p instances) a single `np.bincount` gives the pixel intersection of *every* GT/pred pair → IoU, Dice and relation tests are matrix operations.
#
# | Metric | Definition |
# |---|---|
# | **PQ** | match = GT/pred pair with IoU > 0.5 (unique because instances do not overlap). `SQ` = mean IoU of matches, `RQ` = TP / (TP + ½FP + ½FN), `PQ = SQ·RQ`. Reported *dataset-level* (TP/FP/FN summed over all images) and as a per-image distribution. |
# | **Dice / IoU distribution** | (a) *image level* on the union foreground masks, (b) *instance level* for matched pairs. |
# | **One-to-many** | a GT filament that is related to ≥ 2 predictions (the model *splits* it). |
# | **Many-to-one** | a prediction related to ≥ 2 GT filaments (the model *merges* them). |
# | related | pair with intersection > 0 and ≥ `rel_frac` (10 %) of the smaller of the two areas |

# %% Notebook cell 18
def compact(lab):
    ids = np.unique(lab); ids = ids[ids > 0]
    lut = np.zeros(int(lab.max()) + 1, np.int32); lut[ids] = np.arange(1, len(ids) + 1)
    return lut[lab]

def gt_label_map(GT, image_id):
    # rasterise one annotator set into a contiguous label map (first polygon wins on overlaps)
    meta = GT["images"][image_id]; lab = np.zeros((meta["H"], meta["W"]), np.int32)
    for i, p in enumerate(GT["polys"][image_id], 1):
        m = np.zeros(lab.shape, np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        lab[(m > 0) & (lab == 0)] = i
    return compact(lab)

def overlap_table(gt, pr):
    ng, npr = int(gt.max()), int(pr.max())
    ga = np.bincount(gt.ravel(), minlength=ng + 1)[1:].astype(np.float64)
    pa = np.bincount(pr.ravel(), minlength=npr + 1)[1:].astype(np.float64)
    if ng == 0 or npr == 0:
        return np.zeros((ng, npr)), ga, pa
    key = gt.astype(np.int64).ravel() * (npr + 1) + pr.astype(np.int64).ravel()
    inter = np.bincount(key, minlength=(ng + 1) * (npr + 1)).reshape(ng + 1, npr + 1)[1:, 1:].astype(np.float64)
    return inter, ga, pa

def score_image(gt, pr, pr_scores, cfg=CFG):
    # all rubric quantities for ONE image (gt, pr = label maps)
    inter, ga, pa = overlap_table(gt, pr)
    ng, npr = len(ga), len(pa)
    union = ga[:, None] + pa[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    dice = np.divide(2 * inter, ga[:, None] + pa[None, :], out=np.zeros_like(inter), where=(ga[:, None] + pa[None, :]) > 0)
    match = iou > 0.5
    tp = int(match.sum()); fp, fn = npr - tp, ng - tp
    sq_sum = float(iou[match].sum())
    rel = (inter > 0) & (inter >= cfg.rel_frac * np.minimum(ga[:, None], pa[None, :]))
    g_fg, p_fg = gt > 0, pr > 0
    i_, u_ = (g_fg & p_fg).sum(), (g_fg | p_fg).sum()
    img = dict(n_gt=ng, n_pred=npr, tp=tp, fp=fp, fn=fn, sq_sum=sq_sum,
               pq=(sq_sum / (tp + 0.5 * fp + 0.5 * fn)) if (tp + fp + fn) else np.nan,
               sq=(sq_sum / tp) if tp else (0.0 if (fp + fn) else np.nan),
               rq=(tp / (tp + 0.5 * fp + 0.5 * fn)) if (tp + fp + fn) else np.nan,
               dice_sem=(2 * i_ / (g_fg.sum() + p_fg.sum())) if (g_fg.sum() + p_fg.sum()) else np.nan,
               iou_sem=(i_ / u_) if u_ else np.nan)
    gi, pj = np.nonzero(match)
    matches = pd.DataFrame(dict(iou=iou[gi, pj], dice=dice[gi, pj], gt_area=ga[gi], pred_area=pa[pj]))
    gt_rel = pd.DataFrame(dict(gt_id=np.arange(1, ng + 1), area=ga, n_related_pred=rel.sum(1), matched=match.any(1) if npr else np.zeros(ng, bool),
                               best_iou=iou.max(1) if npr else np.zeros(ng)))
    pr_rel = pd.DataFrame(dict(pred_id=np.arange(1, npr + 1), area=pa, score=pr_scores[:npr] if len(pr_scores) >= npr else np.nan,
                               n_related_gt=rel.sum(0), matched=match.any(0) if ng else np.zeros(npr, bool)))
    return img, matches, gt_rel, pr_rel

def evaluate(preds, GT, obs_list, thr=None, cfg=CFG):
    # preds: {obs: (raw label map, raw scores, disk)}; every annotator set of every observation is scored separately.
    rows, M, GR, PR = [], [], [], []
    for obs in obs_list:
        if obs not in preds or obs not in GT["sets"]: continue
        lab, sc, disk = preds[obs]
        pr, psc = finalize(lab, sc, disk, cfg, thr)
        for iid in GT["sets"][obs]:
            img, matches, gt_rel, pr_rel = score_image(gt_label_map(GT, iid), pr, psc, cfg)
            for df in (matches, gt_rel, pr_rel): df["image_id"] = iid
            img.update(image_id=iid, obs=obs); rows.append(img); M.append(matches); GR.append(gt_rel); PR.append(pr_rel)
    cat = lambda L: pd.concat(L, ignore_index=True) if L else pd.DataFrame()
    return dict(per_image=pd.DataFrame(rows), matches=cat(M), gt_rel=cat(GR), pred_rel=cat(PR))

def summarize(res):
    pi = res["per_image"]
    tp, fp, fn, sq = pi.tp.sum(), pi.fp.sum(), pi.fn.sum(), pi.sq_sum.sum()
    SQ = sq / tp if tp else 0.0; RQ = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) else np.nan
    return dict(PQ=SQ * RQ, SQ=SQ, RQ=RQ, TP=int(tp), FP=int(fp), FN=int(fn),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                mean_image_PQ=pi.pq.mean(), mean_dice_image=pi.dice_sem.mean(), mean_iou_image=pi.iou_sem.mean(),
                mean_dice_instances=res["matches"].dice.mean() if len(res["matches"]) else np.nan,
                mean_iou_instances=res["matches"].iou.mean() if len(res["matches"]) else np.nan,
                n_images=len(pi))

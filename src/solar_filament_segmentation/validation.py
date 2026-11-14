"""Held-out validation, confidence threshold selection, plots, and size analysis."""

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from .config import CFG
from .data_preparation import GT, train_paths, val_obs
from .evaluation import evaluate, summarize
from .inference import run_predictions
from .visualization import plot_evaluation, show_predictions

# %% [markdown] — notebook cell 24
# ## 6. Evaluation on the held-out validation fold
# The whole validation fold (all observations, every annotator set) is predicted once; afterwards the **final confidence threshold** is chosen by sweeping `score_thr` on these stored predictions (no network re-run). Report the full rubric at the chosen threshold.
#
# > The threshold is tuned on the validation fold, so the number below is a slightly optimistic estimate — keep a second fold (or the leaderboard) as the honest test.

# This wrapper groups the original validation cells without changing their statements.
def run_validation(model):
    # %% Notebook cell 25
    VAL_PREDS = run_predictions(model, val_obs, train_paths, CFG, desc="predict validation fold")
    sweep = []
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s = summarize(evaluate(VAL_PREDS, GT, val_obs, thr=thr)); sweep.append(dict(thr=thr, **{k: s[k] for k in ["PQ", "SQ", "RQ", "precision", "recall", "mean_dice_image"]}))
    sweep = pd.DataFrame(sweep); display(sweep.round(3))
    BEST_THR = float(sweep.loc[sweep.PQ.idxmax(), "thr"]); CFG.score_thr = BEST_THR
    print("chosen score threshold:", BEST_THR)
    plt.plot(sweep.thr, sweep.PQ, "o-", label="PQ"); plt.plot(sweep.thr, sweep.precision, "s--", label="precision"); plt.plot(sweep.thr, sweep.recall, "^--", label="recall")
    plt.axvline(BEST_THR, color="gray", ls=":"); plt.legend(); plt.xlabel("score threshold"); plt.title("Threshold sweep (validation fold)"); plt.show()

    # %% Notebook cell 26
    VAL_RES = evaluate(VAL_PREDS, GT, val_obs)
    summ = summarize(VAL_RES)
    display(pd.Series(summ).to_frame("validation fold").round(4))
    plot_evaluation(VAL_RES, title=f"Validation fold {CFG.val_fold} – Mask R-CNN (thr={CFG.score_thr})")

    # %% Notebook cell 27
    # per-observation table: where does the model fail?
    pi = VAL_RES["per_image"].copy()
    display(pi.sort_values("pq").head(8)[["image_id", "n_gt", "n_pred", "tp", "fp", "fn", "pq", "dice_sem"]].round(3))
    show_predictions(VAL_PREDS, val_obs, GT, train_paths, n=3)

    # %% Notebook cell 28
    # how does quality depend on filament size?  (GT instances: recall by size quintile)
    GR = VAL_RES["gt_rel"]
    if len(GR) >= 10:
        GR["size_bin"] = pd.qcut(GR["area"], 5, duplicates="drop")
        tab = GR.groupby("size_bin").agg(n=("matched", "size"), recall=("matched", "mean"), split_rate=("n_related_pred", lambda s: (s >= 2).mean()), best_iou=("best_iou", "mean"))
        display(tab.round(3)); tab["recall"].plot.bar(color="C0", title="GT recall (IoU>0.5) by filament-size quintile [px²]"); plt.show()

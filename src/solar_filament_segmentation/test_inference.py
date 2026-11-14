"""Test-set predictions, visual inspection, statistics, and submission export."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CFG, SMOKE, WORK_DIR
from .data_preparation import GT, test_paths
from .inference import finalize, run_predictions
from .preprocessing import load_gray
from .submission import check_submission, export_submission
from .visualization import crop_to_disk, overlay

# %% [markdown] — notebook cell 29
# ## 7. Test set: inference, visual inspection and submission file
# No ground truth exists for these images, so we can inspect predictions visually and compare their *statistics* with the training distribution (a cheap domain-shift check); the quantitative score comes from the Kaggle leaderboard.
#
# If you later obtain a COCO JSON for the test images, score it with:
# ```python
# GT_TEST = load_gt("path/to/test_annotations.json")
# display(pd.Series(summarize(evaluate(TEST_PREDS, GT_TEST, list(GT_TEST["sets"])))))
# ```

# This wrapper groups the original test and export cells in notebook order.
def run_test_inference(model):
    # %% Notebook cell 30
    test_list = sorted(test_paths)
    if SMOKE: test_list = test_list[:2]
    TEST_PREDS = run_predictions(model, test_list, test_paths, CFG, desc="predict test") if test_list else {}
    print(f"{len(TEST_PREDS)} test images predicted")

    # %% Notebook cell 31
    if TEST_PREDS:
        # ---- qualitative: predictions on random test images
        r = np.random.default_rng(1); pick = list(r.choice(test_list, min(6, len(test_list)), replace=False))
        cols = 3; rows = int(np.ceil(len(pick) / cols))
        fig, ax = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.2 * rows), squeeze=False)
        for a in ax.ravel(): a.axis("off")
        for a, obs in zip(ax.ravel(), pick):
            im = load_gray(test_paths[obs]); lab, sc, disk = TEST_PREDS[obs]; pr, _ = finalize(lab, sc, disk, CFG)
            a_im, a_pr = crop_to_disk([im, pr], disk); a.imshow(overlay(a_im, a_pr)); a.set_title(f"{obs} – {pr.max()} filaments", fontsize=9)
        plt.tight_layout(); plt.show()

        # ---- prediction statistics (compare with the training distribution)
        stat_rows = []
        for obs, (lab, sc, disk) in TEST_PREDS.items():
            pr, psc = finalize(lab, sc, disk, CFG); a = np.bincount(pr.ravel(), minlength=pr.max() + 1)[1:]
            stat_rows += [dict(obs=obs, area=v, score=s_) for v, s_ in zip(a, psc)] or [dict(obs=obs, area=np.nan, score=np.nan)]
        ts = pd.DataFrame(stat_rows)
        tr_area = np.array([cv2.contourArea(p.astype(np.float32)) for iid in GT["polys"] for p in GT["polys"][iid]])
        fig, ax = plt.subplots(1, 3, figsize=(17, 4))
        ts.groupby("obs").size().plot.hist(bins=15, ax=ax[0]); ax[0].set(title="predicted filaments per test image", xlabel="count")
        sns.histplot(np.log10(ts.area.dropna() + 1), stat="density", bins=40, ax=ax[1], color="C1", label="test predictions"); sns.histplot(np.log10(tr_area + 1), stat="density", bins=40, ax=ax[1], color="C0", alpha=.4, label="train GT"); ax[1].legend(); ax[1].set(title="log10 area: predictions vs ground truth")
        sns.histplot(ts.score.dropna(), bins=20, ax=ax[2]); ax[2].set(title="confidence scores of kept predictions")
        plt.tight_layout(); plt.show()

    # %% Notebook cell 33
    sub = export_submission(TEST_PREDS)
    check_submission(WORK_DIR / "submission.csv", list(test_paths))

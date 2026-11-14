"""Original Kaggle RLE submission writer and exported-file checks."""

import numpy as np
import pandas as pd

from .config import CFG, HAS_COCO, WORK_DIR
from .inference import finalize

# The notebook only binds mask_utils when its optional pycocotools import succeeds.
if HAS_COCO:
    from .config import mask_utils

# %% [markdown] — notebook cell 32
# ### 7.1 Export
# * `predictions_test.json` – COCO *results* style: one record per predicted filament with an **RLE** segmentation (lossless, compact), bbox, area, score.
# * `submission.csv` – same content flattened (`file_name, instance_id, score, area, rle_counts, height, width`).
#
# **Adapt the writer to the exact format on the Kaggle "Submission" page** (I could not see it); the rest of the pipeline is independent of it.

# %% Notebook cell 33
def export_submission(preds, cfg=CFG, out_csv=WORK_DIR / "submission.csv"):
    # Kaggle format: one row per predicted filament, columns: filament_id, segmentation_rle (RLE counts only)
    rows = []
    for obs, (lab, sc, disk) in sorted(preds.items()):
        pr, _ = finalize(lab, sc, disk, cfg)
        assert pr.shape == (2048, 2048), (obs, pr.shape)
        for i in range(1, int(pr.max()) + 1):
            m = np.asfortranarray((pr == i).astype(np.uint8))
            counts = mask_utils.encode(m)["counts"]
            counts = counts.decode() if isinstance(counts, bytes) else counts
            rows.append(dict(filament_id=f"{obs}_{i}", segmentation_rle=counts))   # obs = file stem, no extension
    df = pd.DataFrame(rows, columns=["filament_id", "segmentation_rle"])
    df.to_csv(out_csv, index=False)
    n_empty = len(preds) - df["filament_id"].str.rsplit("_", n=1).str[0].nunique()
    print(f"{len(df)} filaments in {len(preds)} images -> {out_csv.name}  ({n_empty} images with no prediction)")
    return df

def check_submission(csv_path, expected_stems):
    # Re-read the file and decode every row, to catch format problems before uploading
    df = pd.read_csv(csv_path, dtype=str)
    assert list(df.columns) == ["filament_id", "segmentation_rle"]
    assert df["filament_id"].is_unique and df["segmentation_rle"].notna().all()
    assert not df["segmentation_rle"].str.contains("['\"]").any(), "quotes inside RLE"
    stems = df["filament_id"].str.rsplit("_", n=1).str[0]
    assert set(stems) <= set(expected_stems), "unknown image ids"
    areas = [int(mask_utils.area({"size": [2048, 2048], "counts": c.encode()})) for c in df["segmentation_rle"]]
    assert min(areas) > 0, "empty mask in file"
    print(f"OK: {len(df)} rows, {stems.nunique()}/{len(expected_stems)} images covered, median area {int(np.median(areas))} px²")

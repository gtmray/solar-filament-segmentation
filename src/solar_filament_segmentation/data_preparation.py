"""Data discovery, COCO annotations, and observation/day-based train-validation folds."""

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, WORK_DIR

# %% Notebook cell 4
def locate_data():
    env = os.environ.get("MAGFILO_ROOT")
    if env:
        return Path(env)
    name = "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(f"./**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError("Annotation JSON not found: attach the competition data or set MAGFILO_ROOT.")
    return Path(hits[0]).parent.parent

ROOT = locate_data()
TRAIN_DIR = ROOT / "train"
ANN_PATH = next(TRAIN_DIR.glob("*.json"))
TRAIN_IMG_DIR, TEST_IMG_DIR = TRAIN_DIR / "train_images", ROOT / "test" / "test_images"

def index_dir(d):
    return {p.stem: p for p in sorted(Path(d).glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}} if Path(d).exists() else {}

train_paths, test_paths = index_dir(TRAIN_IMG_DIR), index_dir(TEST_IMG_DIR)
print(f"train images: {len(train_paths)} | test images: {len(test_paths)}")

# %% [markdown] — notebook cell 5
# ## 1. Data layer
#
# ### 1.1 Ground truth container
# `load_gt` turns a COCO JSON into plain dictionaries (polygons stay vector data until a crop / evaluation needs them). An **image record** is one annotator set; an **observation** is the unique file stem. This one structure serves training *and* evaluation (and any future test ground truth).

# %% Notebook cell 6
def poly_arr(seg):
    # COCO polygon (list holding ONE flat polygon) -> (n,2) float array; empty array if unusable
    if isinstance(seg, list) and len(seg) > 0:
        p = seg[0] if isinstance(seg[0], (list, tuple)) else seg
        a = np.asarray(p, dtype=np.float64)
        if a.size >= 6 and a.size % 2 == 0:
            return a.reshape(-1, 2)
    return np.zeros((0, 2))

def load_gt(json_path):
    # Returns dict(images={image_id: dict(obs,H,W)}, polys={image_id: [Nx2 arrays]}, sets={obs: [image_id,...]})
    with open(json_path) as f:
        coco = json.load(f)
    images, sets, polys = {}, {}, {}
    for im in coco["images"]:
        iid, obs = str(im["id"]), Path(im["file_name"]).stem
        images[iid] = dict(obs=obs, H=int(im["height"]), W=int(im["width"]), file_name=im["file_name"])
        sets.setdefault(obs, []).append(iid)
        polys[iid] = []
    for a in coco["annotations"]:
        p = poly_arr(a["segmentation"])
        if len(p) >= 3 and str(a["image_id"]) in polys:
            polys[str(a["image_id"])].append(p)
    return dict(images=images, polys=polys, sets=sets)

GT = load_gt(ANN_PATH)
print(f"{len(GT['images']):,} annotator sets | {len(GT['sets']):,} observations | {sum(len(v) for v in GT['polys'].values()):,} filaments")

# %% [markdown] — notebook cell 7
# ### 1.2 Folds (continuity with the EDA notebook)
# `folds.csv` (written by the EDA notebook) assigns **every observation to one fold, grouped by calendar day** so that annotator duplicates and neighbouring frames never straddle train/validation. If it is absent we rebuild equivalent day-grouped folds.

# %% Notebook cell 8
def get_folds(GT, n_folds=5, seed=CFG.seed):
    for cand in [WORK_DIR / "folds.csv", Path("./working/folds.csv"), Path("folds.csv")]:
        if cand.exists():
            df = pd.read_csv(cand).drop_duplicates("obs")
            mp = dict(zip(df["obs"], df["fold"]))
            if set(GT["sets"]) <= set(mp):
                print("folds loaded from", cand)
                return mp
    print("folds.csv not found/compatible -> rebuilding day-grouped folds")
    days = sorted({o[:8] for o in GT["sets"]})
    r = np.random.default_rng(seed); r.shuffle(days)
    day_fold = {d: i % n_folds for i, d in enumerate(days)}
    return {o: day_fold[o[:8]] for o in GT["sets"]}

FOLD = get_folds(GT)
obs_all = sorted(o for o in GT["sets"] if o in train_paths)
train_obs = [o for o in obs_all if FOLD[o] != CFG.val_fold]
val_obs   = [o for o in obs_all if FOLD[o] == CFG.val_fold]
assert not set(train_obs) & set(val_obs)
assert not {o[:8] for o in train_obs} & {o[:8] for o in val_obs} or len({o[:8] for o in obs_all}) < 5, "same day in train and val"
print(f"train observations: {len(train_obs)} | validation observations (fold {CFG.val_fold}): {len(val_obs)}")

# Resolve the automatic crop budget after the training split is known.
# Explicit counts (including the smoke-test budget of 4) are preserved.
if CFG.samples_per_epoch is None:
    CFG.samples_per_epoch = 2 * len(train_obs)
print(f"Training schedule: {CFG.epochs} epochs | requested crops/epoch: {CFG.samples_per_epoch}")

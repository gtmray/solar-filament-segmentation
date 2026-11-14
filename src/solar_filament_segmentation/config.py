"""Original notebook imports, configuration, random seeds, and device setup."""

# %% [markdown] — notebook cell 1
# ## 0. Setup and configuration

# %% Notebook cell 2
import os, re, json, glob, math, random, time, warnings, itertools
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch, torchvision
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

try:
    from pycocotools import mask as mask_utils
    HAS_COCO = True
except Exception:
    HAS_COCO = False
    print("pycocotools missing -> RLE export disabled (pip install pycocotools)")

print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cuda:", torch.cuda.is_available())

# %% Notebook cell 3
SMOKE = os.environ.get("FIL_SMOKE") == "1"      # tiny end-to-end run used only to test the code (leave unset for real training)

@dataclass
class Config:
    # ---- data / preprocessing (same as the EDA notebook)
    norm: str = "gauss_bg"          # "raw" | "percentile" | "gauss_bg"  (choose with the EDA ablation)
    disk_margin: float = 1.05       # keep limb prominences: mask at 1.05 R_sun
    crop: int = 1024                # training crop size (full-resolution pixels)
    p_pos: float = 0.8              # probability that a crop is centred on a filament
    min_inst_area: int = 30         # drop instance fragments smaller than this after augmentation
    # ---- model
    pretrained: bool = True         # COCO weights (needs internet; falls back to random init)
    mask_res: int = 28              # RoIAlign output for the mask head (-> 2x larger predicted mask)
    detections_per_img: int = 100
    # ---- optimisation
    epochs: int = 30
    samples_per_epoch: int | None = None  # None -> 2 crops per training image, resolved after splitting; or set a positive integer
    batch_size: int = 2             # images per forward/backward pass
    accumulation_steps: int = 1     # batches per optimiser update; e.g. 4 gives up to 8 images/update
    lr: float = 2e-4
    weight_decay: float = 1e-4
    amp: bool = True
    num_workers: int = 4
    # ---- validation / inference
    val_fold: int = 0
    n_val: int = 30                 # images used for the quick validation during training
    eval_every: int = 1 # frequency of validation (in epochs) doesnt change the gradients or model architecture, but affects how frequently we can see the validation metrics during training
    tile: int = 1024
    stride: int = 768
    low_thr: float = 0.30           # candidates kept at inference (lets us sweep the final threshold afterwards)
    score_thr: float = 0.50         # default final confidence threshold
    min_pred_area: int = 40
    drop_off_disk: bool = True
    rel_frac: float = 0.10          # overlap fraction that defines a "relation" between GT and prediction
    seed: int = 42

CFG = Config()
if SMOKE:
    CFG.crop, CFG.tile, CFG.stride = 512, 512, 512
    CFG.epochs, CFG.samples_per_epoch, CFG.batch_size, CFG.num_workers = 1, 4, 2, 0
    CFG.n_val, CFG.pretrained, CFG.amp, CFG.eval_every = 2, False, False, 1

random.seed(CFG.seed); np.random.seed(CFG.seed); torch.manual_seed(CFG.seed)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("device:", DEVICE, "| smoke test:", SMOKE, "\n", asdict(CFG))

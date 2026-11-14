"""Solar-disk detection, grayscale loading, and disk-aware normalisation."""

import math

import cv2
import numpy as np

from .config import CFG

# %% [markdown] — notebook cell 9
# ### 1.3 Preprocessing functions (identical logic to the EDA notebook)
# Preprocessing operates on the full image; crop selection happens in `FilamentTrainDataset`.
#
# Solar-disk detection (Otsu → largest blob → equivalent circle) and disk-aware normalisation. For speed the Gaussian background is estimated at ¼ resolution (it is smooth by construction) and up-sampled.

# %% Notebook cell 10
def detect_disk(im, work=512):
    H, W = im.shape
    s = work / max(H, W)
    small = cv2.GaussianBlur(cv2.resize(im, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA), (5, 5), 0)
    t, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx((small > max(3.0, 0.6 * t)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cx, cy, r = W / 2, H / 2, 0.45 * min(H, W)
    if cnts:
        c = max(cnts, key=cv2.contourArea); M = cv2.moments(c); rr = math.sqrt(cv2.contourArea(c) / math.pi) / s
        if M["m00"] > 0 and 0.25 * min(H, W) < rr < 0.65 * max(H, W):
            cx, cy, r = M["m10"] / M["m00"] / s, M["m01"] / M["m00"] / s, rr
    return dict(cx=cx, cy=cy, r=r)

def disk_mask(shape, disk, margin=1.0):
    H, W = shape
    yy, xx = np.ogrid[:H, :W]
    return (xx - disk["cx"]) ** 2 + (yy - disk["cy"]) ** 2 <= (disk["r"] * margin) ** 2

def prepare_image(im, disk, mode=CFG.norm):
    # uint8 HxW -> float32 HxW in [0,1]; statistics are taken inside the disk, sky is set to 0
    f = im.astype(np.float32)
    dm = disk_mask(im.shape, disk, 0.98)
    if mode == "raw":
        out = f / 255.0
    elif mode == "percentile":
        a, b = np.percentile(f[dm][::7], [1, 99]); out = (f - a) / (b - a + 1e-6)
    elif mode == "gauss_bg":
        H, W = im.shape; m = dm.astype(np.float32); s = 0.25
        num = cv2.GaussianBlur(cv2.resize(f * m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 15)
        den = cv2.GaussianBlur(cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 15)
        bg = cv2.resize(num / np.maximum(den, 1e-3), (W, H), interpolation=cv2.INTER_LINEAR)
        r = f - bg
        a, b = np.percentile(r[dm][::7], [0.5, 99.5]); out = (r - a) / (b - a + 1e-6)
    else:
        raise ValueError(mode)
    out = np.clip(out, 0, 1).astype(np.float32)
    out[~disk_mask(im.shape, disk, CFG.disk_margin)] = 0
    return out

def load_gray(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert im is not None, path
    return im

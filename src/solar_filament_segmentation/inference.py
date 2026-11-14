"""Full-frame tiled inference, tile merging, and prediction post-processing."""

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import CFG, DEVICE
from .preprocessing import detect_disk, disk_mask, load_gray, prepare_image

# %% [markdown] — notebook cell 15
# ## 3. Inference on a full frame
#
# A 2048² frame is processed as overlapping `tile`² windows (stride 768). Tile predictions are then **merged greedily by confidence**:
#
# * candidates (score ≥ `low_thr`) are sorted by score;
# * a candidate overlapping an already accepted instance by ≥ 30 % of its own area is regarded as the **same filament** (duplicate seen in the overlap, or the continuation of a filament that was cut by a tile border) → its free pixels are **fused** into that instance;
# * otherwise it is accepted as a new instance (only its still-free pixels are written, so instances never overlap).
#
# Result: an `int32` **label map** (0 = background) and an array of scores. Final filtering (score threshold, tiny or off-disk instances) is separate so the threshold can be tuned on validation data without re-running the network.

# %% Notebook cell 16
def _tile_starts(L, t, s):
    return sorted(set(list(range(0, max(L - t, 0) + 1, s)) + [max(L - t, 0)]))

@torch.no_grad()
def predict_frame(model, im, cfg=CFG, device=DEVICE):
    # uint8 gray frame -> (label map uint16 HxW, scores float32 [n_instances])  (not yet thresholded)
    model.eval()
    H, W = im.shape
    disk = detect_disk(im); x = prepare_image(im, disk, cfg.norm); dm = disk_mask(im.shape, disk, cfg.disk_margin)
    t = min(cfg.tile, H, W)
    model.transform.min_size, model.transform.max_size = (t,), t
    cands = []
    for y0 in _tile_starts(H, t, cfg.stride):
        for x0 in _tile_starts(W, t, cfg.stride):
            if not dm[y0:y0 + t, x0:x0 + t].any():
                continue                                                          # tile entirely over the sky
            inp = torch.from_numpy(np.ascontiguousarray(x[y0:y0 + t, x0:x0 + t]))[None].repeat(3, 1, 1).to(device)
            with torch.autocast(device_type=device.type, enabled=(cfg.amp and device.type == "cuda")):
                o = model([inp])[0]
            keep = o["scores"] >= cfg.low_thr
            if keep.any():
                ms = (o["masks"][keep, 0] > 0.5).cpu().numpy(); sc = o["scores"][keep].float().cpu().numpy()
                cands += [(float(s), y0, x0, m) for m, s in zip(ms, sc) if m.sum() >= cfg.min_pred_area // 2]
    cands.sort(key=lambda c: -c[0])

    lab = np.zeros((H, W), np.uint16); scores = []
    for s, y0, x0, m in cands:
        reg = lab[y0:y0 + t, x0:x0 + t]                                            # view into the global label map
        ids, cnt = np.unique(reg[m], return_counts=True)
        nz = ids > 0
        if nz.any() and cnt[nz].max() >= 0.30 * m.sum():                           # same filament -> fuse
            best = ids[nz][np.argmax(cnt[nz])]; reg[m & (reg == 0)] = best
        else:                                                                       # new instance
            free = m & (reg == 0)
            if free.sum() >= cfg.min_pred_area // 2 and len(scores) < 65000:
                scores.append(s); reg[free] = len(scores)
    return lab, np.asarray(scores, np.float32), disk

def finalize(lab, scores, disk, cfg=CFG, thr=None):
    # score threshold + tiny/off-disk removal; returns contiguous label map (int32) and kept scores
    thr = cfg.score_thr if thr is None else thr
    n = len(scores)
    if n == 0:
        return np.zeros(lab.shape, np.int32), scores
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    keep = (scores >= thr) & (area >= cfg.min_pred_area)
    if cfg.drop_off_disk and keep.any():
        ys, xs = np.nonzero(lab > 0)
        order = lab[ys, xs].astype(np.int64)
        cx = np.bincount(order, weights=xs, minlength=n + 1)[1:] / np.maximum(area, 1)
        cy = np.bincount(order, weights=ys, minlength=n + 1)[1:] / np.maximum(area, 1)
        keep &= np.hypot(cx - disk["cx"], cy - disk["cy"]) <= disk["r"] * cfg.disk_margin
    lut = np.zeros(n + 1, np.int32); lut[1:][keep] = np.arange(1, keep.sum() + 1)
    return lut[lab], scores[keep]

# %% Notebook cell 23
def run_predictions(model, obs_list, paths, cfg=CFG, desc="predict"):
    out = {}
    for obs in tqdm(obs_list, desc=desc):
        out[obs] = predict_frame(model, load_gray(paths[obs]), cfg)
    return out

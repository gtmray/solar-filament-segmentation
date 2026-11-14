"""Training crop sampling, polygon masks, augmentation, and batch collation."""

import math

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import detect_disk, load_gray, prepare_image

# %% [markdown] — notebook cell 11
# ### 1.4 Training dataset
# Each epoch contains `max(samples_per_epoch, len(train_obs))` crops, so every training observation contributes at least one crop. The requested count must be a positive integer. For `N` observations and `L` effective crops, each image gets `L // N` crops, and `L % N` randomly chosen distinct images get one extra. Assignments are shuffled and crop randomness changes each epoch, reproducibly from `seed`. This covers images, not every filament or annotator set, and does not guarantee nonempty masks.
#
# Every sample:
# 1. uses its assigned observation and picks **one random annotator set** (their disagreement acts as label noise / augmentation);
# 2. normalises the full frame, then picks a window of 1.5×crop centred on a random filament vertex (probability `p_pos`) or a random disk position (which can also contain filaments);
# 3. rasterises **only the polygons that touch the window** (cheap) as separate instance masks;
# 4. applies **one affine transform** (rotation ±180°, scale 0.9–1.1) to image (bilinear) and masks (**nearest-neighbour**) while cropping to `crop`² — the larger window avoids empty corners after rotation;
# 5. random flip (harmless with a single class), contrast/brightness, Gaussian noise, JPEG-compression artefacts;
# 6. derives boxes from the transformed masks and discards fragments < `min_inst_area`.
#
# Images are fed as 3 identical channels so the COCO-pre-trained stem can be used unchanged.

# %% Notebook cell 12
class FilamentTrainDataset(Dataset):
    def __init__(self, obs_list, GT, paths, cfg, length=None):
        self.obs, self.GT, self.paths, self.cfg = list(obs_list), GT, paths, cfg
        if not self.obs:
            raise ValueError("At least one training observation is required.")
        requested = cfg.samples_per_epoch if length is None else length
        if isinstance(requested, (bool, np.bool_)) or not isinstance(requested, (int, np.integer)) or requested < 1:
            raise ValueError("samples_per_epoch (or length) must be a positive integer.")
        self.length = max(int(requested), len(self.obs))
        self.set_epoch(0)

    def set_epoch(self, epoch):
        # Called before creating the loader iterator; workers receive this epoch's schedule.
        self.epoch = int(epoch)
        rng = np.random.default_rng(np.random.SeedSequence([self.cfg.seed, self.epoch]))
        repeats, extra = divmod(self.length, len(self.obs))
        self.obs_indices = np.concatenate([
            np.tile(np.arange(len(self.obs)), repeats),
            rng.permutation(len(self.obs))[:extra],
        ])
        rng.shuffle(self.obs_indices)

    def __len__(self):
        return self.length

    def _centre(self, rng, polys, disk, W, H):
        if len(polys) and rng.random() < self.cfg.p_pos:                     # positive: around a random filament vertex
            p = polys[rng.integers(len(polys))]; v = p[rng.integers(len(p))]
            j = self.cfg.crop // 3
            return v[0] + rng.integers(-j, j + 1), v[1] + rng.integers(-j, j + 1)
        for _ in range(50):                                                   # negative: random point inside the disk
            ang, rad = rng.uniform(0, 2 * np.pi), disk["r"] * math.sqrt(rng.uniform(0, 0.9))
            return disk["cx"] + rad * math.cos(ang), disk["cy"] + rad * math.sin(ang)

    def __getitem__(self, idx):
        cfg = self.cfg
        # Changing the epoch changes the random choices for crop location, annotator set, rotation, scaling, flips, and photometric augmentation.
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, self.epoch, int(idx)])) # New crops are generated during every epoch
        obs = self.obs[self.obs_indices[idx]]
        iid = self.GT["sets"][obs][rng.integers(len(self.GT["sets"][obs]))]            # random annotator set
        im = load_gray(self.paths[obs]); H, W = im.shape
        disk = detect_disk(im); x = prepare_image(im, disk, cfg.norm)
        polys = self.GT["polys"][iid]
        big = int(min(round(cfg.crop * 1.5), H, W))
        cx, cy = self._centre(rng, polys, disk, W, H)
        x0, y0 = int(np.clip(cx - big / 2, 0, W - big)), int(np.clip(cy - big / 2, 0, H - big))
        win = np.ascontiguousarray(x[y0:y0 + big, x0:x0 + big])

        masks = []
        for p in polys:                                                                  # rasterise polygons touching the window
            q = p - np.array([x0, y0])
            if q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > big or q[:, 1].min() > big:
                continue
            m = np.zeros((big, big), np.uint8); cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1); masks.append(m)

        ang, sc = rng.uniform(-180, 180), rng.uniform(0.9, 1.1)                          # ONE affine for image + masks
        M = cv2.getRotationMatrix2D((big / 2, big / 2), ang, sc)
        M[0, 2] += cfg.crop / 2 - big / 2; M[1, 2] += cfg.crop / 2 - big / 2
        img = cv2.warpAffine(win, M, (cfg.crop, cfg.crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        masks = [cv2.warpAffine(m, M, (cfg.crop, cfg.crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for m in masks]

        if rng.random() < 0.5:                                                            # flips (single class => chirality irrelevant)
            img = img[:, ::-1]; masks = [m[:, ::-1] for m in masks]
        if rng.random() < 0.5:
            img = img[::-1]; masks = [m[::-1] for m in masks]
        img = np.ascontiguousarray(img)
        if rng.random() < 0.7:                                                            # photometric
            img = np.clip(img * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05), 0, 1)
        if rng.random() < 0.3:
            img = np.clip(img + rng.normal(0, rng.uniform(0.005, 0.02), img.shape), 0, 1)
        if rng.random() < 0.3:
            ok, enc = cv2.imencode(".jpg", (img * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        boxes, keep = [], []
        for m in masks:
            if m.sum() < cfg.min_inst_area: continue
            ys, xs = np.nonzero(m); boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]); keep.append(m)
        n = len(keep)
        target = dict(boxes=torch.as_tensor(np.array(boxes, np.float32).reshape(-1, 4)),
                      labels=torch.ones((n,), dtype=torch.int64),
                      masks=torch.as_tensor(np.stack(keep) if n else np.zeros((0, cfg.crop, cfg.crop), np.uint8)),
                      image_id=torch.tensor([idx]), iscrowd=torch.zeros((n,), dtype=torch.int64))
        target["area"] = (target["boxes"][:, 2] - target["boxes"][:, 0]) * (target["boxes"][:, 3] - target["boxes"][:, 1])
        return torch.from_numpy(img.astype(np.float32))[None].repeat(3, 1, 1), target

def collate(batch):
    return tuple(zip(*batch))

"""
common.py  -  numpy/cv2-only utilities (no torch needed)

Config, COCO -> mask rasterisation, dataset splits, metrics, fusion of
YOLO + Attention-UNet, instance post-processing, RLE / COCO export.
"""
from __future__ import annotations
import os, json, glob, argparse
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2


# ----------------------------------------------------------------------------
# Config  (every field can be overridden from the CLI:  --yolo_epochs 120 ...)
# ----------------------------------------------------------------------------
@dataclass
class Cfg:
    data_root: str = ""          # folder that contains train/ and test/ (auto-detected if empty)
    out: str = "./outputs"       # everything is written here  (Kaggle: /kaggle/working/outputs)
    seed: int = 0
    val_frac: float = 0.10       # split is grouped by observation day -> no near-duplicate leakage

    # ---- YOLO (stage 1: find every filament, coarse instance masks) ----
    yolo_model: str = "yolo11m-seg.pt"   # or yolov8m-seg.pt / yolo11l-seg.pt
    yolo_imgsz: int = 1536               # 2048 is better for tiny filaments if GPU memory allows
    yolo_epochs: int = 10
    yolo_batch: int = 1
    yolo_conf: float = 0.10              # low on purpose: the fusion step removes false alarms
    
    resume: int = 0
    # ---- Attention U-Net (stage 2: pixel-precise, full-resolution detail) ----
    tile: int = 512
    stride: int = 384
    unet_base: int = 32
    unet_epochs: int = 30
    unet_batch: int = 8
    unet_lr: float = 3e-4
    crops_per_epoch: int = 2400
    pos_frac: float = 0.7                # fraction of training crops centred on a filament
    full_val_every: int = 2              # full-image validation every N epochs
    workers: int = 4


def cfg_from_cli(parser: argparse.ArgumentParser):
    for f in fields(Cfg):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    ns, _ = parser.parse_known_args()
    return Cfg(**{f.name: getattr(ns, f.name) for f in fields(Cfg)}), ns


# ----------------------------------------------------------------------------
# Paths / IO
# ----------------------------------------------------------------------------
def ensure(p) -> Path:
    p = Path(p); p.mkdir(parents=True, exist_ok=True); return p


def locate_dataset(data_root: str = ""):
    """Find <root>/train/*Annotations*train*.json, <root>/train/train_images, <root>/test/test_images."""
    cands = [data_root] if data_root else []
    cands += ["/kaggle/input", ".", "./data", "/mnt/user-data/uploads", "/home/claude/data"]
    for c in cands:
        if not c or not os.path.exists(c):
            continue
        hits = glob.glob(os.path.join(c, "**", "*Annotations*train*.json"), recursive=True)
        if hits:
            ann = Path(hits[0])
            root = ann.parent.parent
            return dict(ann=ann, train_dir=ann.parent / "train_images",
                        test_dir=root / "test" / "test_images", root=root)
    raise FileNotFoundError("Could not find the annotation json. Pass --data_root <folder>.")


def read_gray(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return im


# ----------------------------------------------------------------------------
# COCO -> masks
# ----------------------------------------------------------------------------
def rasterize_instances(anns, h, w) -> np.ndarray:
    """uint16 label map, 0 = background, k = k-th filament.
    Uses pycocotools = the same polygon->pixel convention the organisers' scorer decodes with,
    so our training masks / validation numbers match the leaderboard geometry (matters for 4-5 px wide filaments)."""
    from pycocotools import mask as mu
    inst = np.zeros((h, w), np.uint16)
    for k, a in enumerate(sorted(anns, key=lambda a: -a["area"]), 1):   # big first, small on top
        polys = [r for r in a["segmentation"] if len(r) >= 6]
        if polys:
            inst[mu.decode(mu.merge(mu.frPyObjects(polys, h, w))) > 0] = k
    return inst


def make_split(stems, val_frac, seed):
    """Group by observation day (first 8 chars of file name = YYYYMMDD) to avoid leakage."""
    days = sorted({s[:8] for s in stems})
    rng = np.random.default_rng(seed); rng.shuffle(days)
    n_val_target = max(1, int(round(len(stems) * val_frac)))
    val_days, n = set(), 0
    for d in days:
        if n >= n_val_target:
            break
        val_days.add(d); n += sum(s[:8] == d for s in stems)
    return {s: ("val" if s[:8] in val_days else "train") for s in stems}


# ----------------------------------------------------------------------------
# Network input features   (2 channels: normalised intensity + local contrast)
# ----------------------------------------------------------------------------
def make_input(img_u8: np.ndarray) -> np.ndarray:
    f = img_u8.astype(np.float32) / 255.0
    bg = cv2.GaussianBlur(f, (0, 0), 20)
    d = f - bg
    sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 20))
    sd = np.maximum(sd, 0.02)
    c = np.clip(d / sd, -4, 4) / 4.0            # dark filaments => strongly negative
    return np.stack([(f - 0.5) / 0.25, c]).astype(np.float32)


# ----------------------------------------------------------------------------
# Post-processing & fusion
# ----------------------------------------------------------------------------
def to_instances(mask, merge_r=10, min_area=20) -> np.ndarray:
    """Remove specks, then merge segments closer than 2*merge_r px into ONE filament object."""
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, np.uint16)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    m = keep[lab].astype(np.uint8)
    if m.sum() == 0:
        return np.zeros(m.shape, np.uint16)
    d = m
    if merge_r > 0:
        d = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_r + 1,) * 2))
    _, lab2 = cv2.connectedComponents(d, connectivity=8)
    return (lab2 * m).astype(np.uint16)


def relabel(inst):
    ids = np.unique(inst); ids = ids[ids > 0]
    lut = np.zeros(int(inst.max()) + 1, np.int32); lut[ids] = np.arange(1, len(ids) + 1)
    return lut[inst].astype(np.int32), len(ids)


@dataclass
class FusionParams:
    t_roi: float = 0.40      # U-Net threshold inside YOLO regions (permissive -> keeps faint details)
    t_hi: float = 0.70       # U-Net threshold anywhere else (strict -> rescues filaments YOLO missed)
    roi_dil: int = 20        # px: how far around a YOLO mask the permissive threshold applies
    yolo_core_conf: float = 0.35
    use_yolo: int = 1        # also add confident YOLO masks (helps when U-Net is under-confident)
    merge_r: int = 10
    min_area: int = 20


def fuse(p, yinst, yscores, fp: FusionParams) -> np.ndarray:
    ymask = yinst > 0
    m = p >= fp.t_hi
    if ymask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fp.roi_dil + 1,) * 2)
        roi = cv2.dilate(ymask.astype(np.uint8), k) > 0
        m |= (p >= fp.t_roi) & roi
        if fp.use_yolo and len(yscores):
            keep_ids = np.where(np.asarray(yscores) >= fp.yolo_core_conf)[0] + 1
            if len(keep_ids):
                m |= np.isin(yinst, keep_ids)
    return m


def finalize(mask, p, yinst, yscores, fp: FusionParams):
    """mask -> instance map + per-instance confidence."""
    inst = to_instances(mask, fp.merge_r, fp.min_area)
    n = int(inst.max())
    scores = np.zeros(n, np.float32)
    for k in range(1, n + 1):
        sel = inst == k
        s = float(p[sel].mean())
        ids = np.unique(yinst[sel]); ids = ids[ids > 0]
        if len(ids) and len(yscores):
            s = max(s, float(np.max(np.asarray(yscores)[ids - 1])))
        scores[k - 1] = s
    return inst, scores


def variants(p, yinst, yscores, fp: FusionParams):
    """The three predictions we always compare: YOLO alone, U-Net alone, fused."""
    out = {}
    keep = np.where(np.asarray(yscores) >= fp.yolo_core_conf)[0] + 1 if len(yscores) else []
    yi = np.where(np.isin(yinst, keep), yinst, 0) if len(keep) else np.zeros_like(yinst)
    yi, n = relabel(yi)
    ys = np.asarray(yscores)[np.asarray(keep) - 1] if len(keep) else np.zeros(0)
    out["yolo"] = (yi, ys)
    out["unet"] = finalize(p >= 0.5, p, np.zeros_like(yinst), [], fp)
    out["fused"] = finalize(fuse(p, yinst, yscores, fp), p, yinst, yscores, fp)
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _iou_matrix(pi, gi, npred, ngt):
    sel = (pi > 0) | (gi > 0)
    pair = pi[sel].astype(np.int64) * (ngt + 1) + gi[sel]
    cnt = np.bincount(pair, minlength=(npred + 1) * (ngt + 1)).reshape(npred + 1, ngt + 1)
    inter = cnt[1:, 1:].astype(np.float64)
    ap = cnt[1:, :].sum(1); ag = cnt[:, 1:].sum(0)
    union = ap[:, None] + ag[None, :] - inter
    return inter / np.maximum(union, 1)


def _match(iou, scores, thr):
    tp = np.zeros(len(scores), bool); used = np.zeros(iou.shape[1], bool)
    for i in np.argsort(-np.asarray(scores)):
        if iou.shape[1] == 0:
            break
        cand = np.where(used, -1.0, iou[i]); j = int(np.argmax(cand))
        if cand[j] >= thr:
            tp[i] = True; used[j] = True
    return tp, used


def average_precision(scores, tps, n_gt):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores)); tp = np.asarray(tps, float)[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


_K3 = np.ones((3, 3), np.uint8)
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
SIZE_BINS = [0, 250, 600, 1500, 4000, 10 ** 9]
SIZE_LABELS = ["<250 px", "250-600", "600-1.5k", "1.5k-4k", ">4k px"]


class Evaluator:
    """
    Accumulates dataset-level metrics.  light=True skips the (slower) skeleton /
    thin-structure metrics - used inside the hyper-parameter search.

    summary()['PQ'] is the competition metric (Panoptic Quality, a GT/prediction pair is a
    hit when IoU > 0.5; PQ = sum(IoU of hits) / (TP + 0.5 FP + 0.5 FN)), re-implemented from the
    organisers' self-evaluation notebook. The other numbers are diagnostics.
    """
    def __init__(self, thrs=(0.5, 0.75), tol=2, light=False):
        self.thrs, self.tol, self.light = thrs, tol, light
        self.tp = self.fp = self.fn = 0
        self.img_iou, self.img_f1 = [], []
        self.ap_s = {t: [] for t in thrs}; self.ap_tp = {t: [] for t in thrs}
        self.n_gt = 0; self.gt_hit = {t: 0 for t in thrs}
        self.bf = np.zeros(4)
        self.thin = np.zeros(2); self.sk_rec = np.zeros(2); self.sk_prec = np.zeros(2)
        self.gt_rows = []            # (area, recall_of_that_filament)
        self.pq = np.zeros(4)        # official metric: sum IoU of TP, #TP, #FP, #FN  (hit = IoU > 0.5)

    def add(self, pred_inst, scores, gt_inst):
        pm = pred_inst > 0; gm = gt_inst > 0
        tp = int((pm & gm).sum()); fp = int((pm & ~gm).sum()); fn = int((~pm & gm).sum())
        self.tp += tp; self.fp += fp; self.fn += fn
        if tp + fp + fn > 0:
            self.img_iou.append(tp / (tp + fp + fn)); self.img_f1.append(2 * tp / (2 * tp + fp + fn))

        # instance level
        pi, npred = relabel(pred_inst); gi, ngt = relabel(gt_inst)
        self.n_gt += ngt
        sc = np.asarray(scores, float)[:npred] if len(scores) else np.ones(npred)
        if len(sc) < npred:
            sc = np.ones(npred)
        iou = _iou_matrix(pi, gi, npred, ngt) if npred and ngt else np.zeros((npred, ngt))
        # ---- official Panoptic Quality bookkeeping (identical logic to the organisers' notebook) ----
        if ngt == 0:
            self.pq[2] += npred
        elif npred == 0:
            self.pq[3] += ngt
        else:
            hit = iou > 0.5
            self.pq += [iou[hit].sum(), hit.sum(), (hit.sum(0) == 0).sum(), (hit.sum(1) == 0).sum()]
        for t in self.thrs:
            tpf, used = _match(iou, sc, t) if npred else (np.zeros(0, bool), np.zeros(ngt, bool))
            self.ap_s[t] += list(sc); self.ap_tp[t] += list(tpf); self.gt_hit[t] += int(used.sum())

        # per-filament recall (for size-bucket analysis)
        for k in range(1, ngt + 1):
            g = gi == k; a = int(g.sum())
            self.gt_rows.append((a, float((pm & g).sum()) / max(a, 1)))

        if self.light:
            return                      # hyper-parameter search: only pixel + instance + PQ
        gb = gm.astype(np.uint8); pb = pm.astype(np.uint8)
        # boundary F1 (tolerance tol px)
        gbd = (gb > 0) & (cv2.erode(gb, _K3) == 0); pbd = (pb > 0) & (cv2.erode(pb, _K3) == 0)
        if gbd.any() and pbd.any():
            dg = cv2.distanceTransform((~gbd).astype(np.uint8), cv2.DIST_L2, 3)
            dp = cv2.distanceTransform((~pbd).astype(np.uint8), cv2.DIST_L2, 3)
            self.bf += [(dg[pbd] <= self.tol).sum(), pbd.sum(), (dp[gbd] <= self.tol).sum(), gbd.sum()]
        else:
            self.bf += [0, pbd.sum(), 0, gbd.sum()]
        # thin structures (parts narrower than ~5 px: barbs, tails, fine edges)
        thin = (gb > 0) & (cv2.morphologyEx(gb, cv2.MORPH_OPEN, _K5) == 0)
        self.thin += [(thin & pm).sum(), thin.sum()]
        # skeleton based recall / precision  (clDice components)
        from skimage.morphology import skeletonize
        sg = skeletonize(gm) if gm.any() else np.zeros_like(gm)
        sp = skeletonize(pm) if pm.any() else np.zeros_like(pm)
        pm_d = cv2.dilate(pb, _K3) > 0; gm_d = cv2.dilate(gb, _K3) > 0
        self.sk_rec += [(sg & pm_d).sum(), sg.sum()]
        self.sk_prec += [(sp & gm_d).sum(), sp.sum()]

    def summary(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        s = dict(
            iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
            dice=2 * tp / max(2 * tp + fp + fn, 1),
            mean_image_iou=float(np.mean(self.img_iou)) if self.img_iou else 0.0,
        )
        s["PQ"] = float(self.pq[0] / max(self.pq[1] + 0.5 * self.pq[2] + 0.5 * self.pq[3], 1e-9))
        bp = self.bf[0] / max(self.bf[1], 1); br = self.bf[2] / max(self.bf[3], 1)
        s["boundary_f1"] = 2 * bp * br / max(bp + br, 1e-9)
        for t in self.thrs:
            s[f"AP@{t}"] = average_precision(self.ap_s[t], self.ap_tp[t], self.n_gt)
            s[f"hit_rate@{t}"] = self.gt_hit[t] / max(self.n_gt, 1)
            s[f"miss_rate@{t}"] = 1 - s[f"hit_rate@{t}"]
        if not self.light:
            s["thin_pixel_recall"] = self.thin[0] / max(self.thin[1], 1)
            tprec = self.sk_prec[0] / max(self.sk_prec[1], 1); tsens = self.sk_rec[0] / max(self.sk_rec[1], 1)
            s["skeleton_recall"] = tsens
            s["clDice"] = 2 * tprec * tsens / max(tprec + tsens, 1e-9)
        rows = np.array(self.gt_rows) if self.gt_rows else np.zeros((0, 2))
        for i, lab in enumerate(SIZE_LABELS):
            sel = (rows[:, 0] >= SIZE_BINS[i]) & (rows[:, 0] < SIZE_BINS[i + 1]) if len(rows) else np.zeros(0, bool)
            s[f"detected[{lab}]"] = float((rows[sel, 1] >= 0.5).mean()) if sel.any() else float("nan")
            s[f"n[{lab}]"] = int(sel.sum())
        s["n_gt_filaments"] = self.n_gt
        return s


# ----------------------------------------------------------------------------
# Export helpers
# ----------------------------------------------------------------------------
def coco_rle(mask: np.ndarray) -> str:
    """Compressed COCO RLE string (what the Kaggle scorer decodes with pycocotools)."""
    from pycocotools import mask as mu
    r = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    return r["counts"].decode("ascii") if isinstance(r["counts"], bytes) else r["counts"]


def mask_to_polygons(mask: np.ndarray):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1).astype(float).tolist() for c in cs if len(c) >= 3]
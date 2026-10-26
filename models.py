"""
models.py  -  everything that needs torch / ultralytics

  * YOLO-seg training + prediction wrapper         (stage 1: where are the filaments?)
  * Attention U-Net, tile dataset, loss, training  (stage 2: pixel-precise detail @ full res)
  * sliding-window full-resolution inference
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from common import Cfg, ensure, read_gray, make_input, FusionParams


# =============================================================================
# 1) YOLO
# =============================================================================
def train_yolo(cfg: Cfg):
    from ultralytics import YOLO
    out = Path(cfg.out)
    last = out / "yolo" / "run" / "weights" / "last.pt"
    best = out / "yolo" / "run" / "weights" / "best.pt"

    if cfg.resume and last.exists():
        # Restores weights, optimizer, LR schedule and epoch counter from last.pt.
        # All other arguments come from the saved run, so nothing else is passed.
        YOLO(str(last)).train(resume=True)
        return best
    model = YOLO(cfg.yolo_model)
    model.train(
        data=str(out / "yolo_data" / "data.yaml"),
        imgsz=cfg.yolo_imgsz, epochs=cfg.yolo_epochs, batch=cfg.yolo_batch,
        project=str(out / "yolo"), name="run", exist_ok=True,
        single_cls=True,              # chirality classes are merged: we segment "filament"
        overlap_mask=False, mask_ratio=1,   # mask_ratio=1: do NOT downsample masks (thin structures!)
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.25,   # grayscale data: only brightness jitter
        degrees=10, scale=0.3, translate=0.1, fliplr=0.5, flipud=0.5, mosaic=1.0,
        close_mosaic=10, cos_lr=True, patience=30, plots=True, amp=True,
        workers=cfg.workers, seed=cfg.seed,
    )
    return out / "yolo" / "run" / "weights" / "best.pt"


class YoloPredictor:
    def __init__(self, weights, imgsz=1536, conf=0.10, iou=0.5, device=None):
        from ultralytics import YOLO
        self.m = YOLO(str(weights)); self.imgsz, self.conf, self.iou, self.device = imgsz, conf, iou, device

    def __call__(self, path):
        r = self.m.predict(source=str(path), imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                           max_det=300, verbose=False, device=self.device)[0]
        h, w = r.orig_shape
        inst = np.zeros((h, w), np.uint16)
        if r.masks is None or len(r.masks) == 0:
            return inst, np.zeros(0, np.float32)
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        order = np.argsort(scores)                    # low score first -> high score painted last
        remap = {int(o): i for i, o in enumerate(order)}
        for o in order:
            pts = np.asarray(r.masks.xy[int(o)], np.float64)
            if len(pts) >= 3:
                cv2.fillPoly(inst, [np.round(pts * 16).astype(np.int32)], int(o) + 1, shift=4)
        return inst, scores            # inst id k  <->  scores[k-1]


# =============================================================================
# 2) Attention U-Net
# =============================================================================
class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.b(x)


class AttentionGate(nn.Module):
    """Additive attention (Oktay et al. 2018): the decoder signal g decides which skip-connection
    pixels are relevant -> suppresses granulation / plage / limb clutter, keeps filament pixels."""
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.wx = nn.Sequential(nn.Conv2d(f_l, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)
        self.last = None

    def forward(self, g, x):
        a = self.psi(self.act(self.wg(g) + self.wx(x)))
        self.last = a.detach()
        return x * a


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=2, base=32, depth=5):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList([ConvBlock(in_ch if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)])
        self.att = nn.ModuleList([AttentionGate(ch[i - 1], ch[i - 1], ch[i - 1] // 2) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([ConvBlock(ch[i - 1] * 2, ch[i - 1]) for i in range(depth - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = self.pool(x)
        for up, att, dec in zip(self.up, self.att, self.dec):
            x = up(x); s = skips.pop()
            x = dec(torch.cat([att(x, s), x], 1))
        return self.head(x)


# ---- loss: BCE + Dice + Focal-Tversky (recall-oriented -> keeps thin details) -----------
def seg_loss(logits, y, pos_weight=5.0):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(pos_weight, device=y.device))
    p = torch.sigmoid(logits)
    inter = (p * y).sum(); dice = 1 - (2 * inter + 1) / (p.sum() + y.sum() + 1)
    a, b, g = 0.3, 0.7, 0.75                                 # penalise false negatives more
    tp = inter; fp = (p * (1 - y)).sum(); fn = ((1 - p) * y).sum()
    tv = (1 - (tp + 1) / (tp + a * fp + b * fn + 1)) ** g
    return bce + dice + tv


# ---- dataset: random full-resolution crops, biased towards filaments ---------------------
class CropDS(Dataset):
    def __init__(self, items, size=512, n=2400, pos_frac=0.7, train=True, fixed=None, margin=64):
        self.items, self.size, self.n, self.pos, self.train, self.fixed, self.m = items, size, n, pos_frac, train, fixed, margin

    def __len__(self):
        return len(self.fixed) if self.fixed is not None else self.n

    def _xy(self, it, rng, pos):
        s, H, W = self.size, it["h"], it["w"]
        if pos and len(it["centers"]):
            cx, cy = it["centers"][rng.integers(len(it["centers"]))]
            x0 = int(cx - s / 2 + rng.integers(-s // 3, s // 3 + 1)); y0 = int(cy - s / 2 + rng.integers(-s // 3, s // 3 + 1))
        else:
            x0 = int(rng.integers(0, W - s + 1)); y0 = int(rng.integers(0, H - s + 1))
        return int(np.clip(x0, 0, W - s)), int(np.clip(y0, 0, H - s))

    def __getitem__(self, i):
        if self.fixed is not None:
            ii, x0, y0 = self.fixed[i]; it = self.items[ii]; rng = np.random.default_rng(i)
        else:
            rng = np.random.default_rng()
            it = self.items[rng.integers(len(self.items))]
            x0, y0 = self._xy(it, rng, rng.random() < self.pos)
        s, m = self.size, self.m
        img = read_gray(it["path"]); H, W = img.shape
        xa, ya, xb, yb = max(0, x0 - m), max(0, y0 - m), min(W, x0 + s + m), min(H, y0 + s + m)
        reg = img[ya:yb, xa:xb].astype(np.float32)
        if self.train:                                          # intensity augmentation
            reg = np.clip(reg * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
            reg = np.clip(reg + rng.normal(0, rng.uniform(0, 3), reg.shape), 0, 255)
        x = make_input(reg.astype(np.uint8))[:, y0 - ya:y0 - ya + s, x0 - xa:x0 - xa + s]
        inst = cv2.imread(it["inst"], cv2.IMREAD_UNCHANGED)
        y = (inst[y0:y0 + s, x0:x0 + s] > 0).astype(np.float32)[None]
        if self.train:
            k = int(rng.integers(4)); x = np.rot90(x, k, (1, 2)); y = np.rot90(y, k, (1, 2))
            if rng.random() < 0.5: x = x[:, :, ::-1]; y = y[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def _gauss_window(t):
    g = cv2.getGaussianKernel(t, t / 4).astype(np.float32)
    return np.maximum(g @ g.T / (g @ g.T).max(), 1e-3)


@torch.no_grad()
def predict_full(model, img_u8, device, tile=512, stride=384, tta=True, bs=8):
    """Sliding-window inference on the *full 2048x2048* image -> probability map (H,W) float32."""
    model.eval()
    x = torch.from_numpy(make_input(img_u8)); _, H, W = x.shape
    ys = list(range(0, H - tile + 1, stride)); xs = list(range(0, W - tile + 1, stride))
    if ys[-1] != H - tile: ys.append(H - tile)
    if xs[-1] != W - tile: xs.append(W - tile)
    pos = [(a, b) for a in ys for b in xs]
    win = _gauss_window(tile); acc = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    amp = torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda"))
    for i in range(0, len(pos), bs):
        chunk = pos[i:i + bs]
        b = torch.stack([x[:, a:a + tile, c:c + tile] for a, c in chunk]).to(device)
        with amp:
            p = torch.sigmoid(model(b))
            if tta:
                p = p + torch.sigmoid(model(b.flip(-1))).flip(-1) + torch.sigmoid(model(b.flip(-2))).flip(-2)
                p = p / 3
        p = p.float().cpu().numpy()[:, 0]
        for (a, c), pp in zip(chunk, p):
            acc[a:a + tile, c:c + tile] += pp * win; wsum[a:a + tile, c:c + tile] += win
    return acc / wsum


def get_attention_maps(model):
    return [a.last for a in model.att if a.last is not None]


# ---- training ------------------------------------------------------------------------------
def train_unet(cfg: Cfg, items):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ensure(Path(cfg.out) / "unet")
    tr = [it for it in items if it["split"] == "train"]; va = [it for it in items if it["split"] == "val"]
    rng = np.random.default_rng(cfg.seed)
    fixed = []                                           # fixed validation crops (loss curve is comparable across epochs)
    ds_tmp = CropDS(va, cfg.tile, train=False)
    for ii, it in enumerate(va):
        for pos in (True, True, False):
            fixed.append((ii, *ds_tmp._xy(it, rng, pos)))
    dl_tr = DataLoader(CropDS(tr, cfg.tile, cfg.crops_per_epoch, cfg.pos_frac, True), batch_size=cfg.unet_batch,
                       num_workers=cfg.workers, drop_last=True, persistent_workers=cfg.workers > 0)
    dl_va = DataLoader(CropDS(va, cfg.tile, train=False, fixed=fixed), batch_size=cfg.unet_batch, num_workers=cfg.workers)

    model = AttentionUNet(2, cfg.unet_base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.unet_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.unet_lr, total_steps=cfg.unet_epochs * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    hist, best = [], -1.0

    for ep in range(1, cfg.unet_epochs + 1):
        t0 = time.time(); model.train(); L = I = U = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = model(x)
            loss = seg_loss(lg.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            pr = (lg.detach() > 0).float(); L += loss.item(); I += (pr * y).sum().item(); U += ((pr + y) > 0).float().sum().item()
        row = dict(epoch=ep, train_loss=L / len(dl_tr), train_iou=I / max(U, 1))

        model.eval(); L = I = U = 0.0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev); lg = model(x).float()
                L += seg_loss(lg, y).item(); pr = (lg > 0).float()
                I += (pr * y).sum().item(); U += ((pr + y) > 0).float().sum().item()
        row.update(val_loss=L / len(dl_va), val_iou=I / max(U, 1))

        if ep % cfg.full_val_every == 0 or ep == cfg.unet_epochs:       # full-image validation @ 2048x2048
            tp = fp = fn = 0
            for it in va:
                p = predict_full(model, read_gray(it["path"]), dev, cfg.tile, cfg.stride, tta=False)
                g = cv2.imread(it["inst"], cv2.IMREAD_UNCHANGED) > 0; pm = p >= 0.5
                tp += (pm & g).sum(); fp += (pm & ~g).sum(); fn += (~pm & g).sum()
            row.update(val_full_iou=tp / max(tp + fp + fn, 1), val_full_f1=2 * tp / max(2 * tp + fp + fn, 1))
            if row["val_full_f1"] > best:
                best = row["val_full_f1"]; torch.save(model.state_dict(), out / "unet_best.pt")
        torch.save(model.state_dict(), out / "unet_last.pt")
        hist.append(row); json.dump(hist, open(out / "history.json", "w"), indent=1)
        print(f"[unet {ep:3d}/{cfg.unet_epochs}] " + "  ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    return out / "unet_best.pt"


# ---- one object holding both models, used by `infer` -------------------------------------
class Predictor:
    def __init__(self, cfg: Cfg, yolo_w, unet_w):
        self.cfg = cfg; self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YoloPredictor(yolo_w, cfg.yolo_imgsz, cfg.yolo_conf)
        self.unet = AttentionUNet(2, cfg.unet_base).to(self.dev)
        self.unet.load_state_dict(torch.load(unet_w, map_location=self.dev)); self.unet.eval()

    def __call__(self, path):
        img = read_gray(path)
        yinst, ys = self.yolo(path)
        p = predict_full(self.unet, img, self.dev, self.cfg.tile, self.cfg.stride, tta=True)
        return p, yinst, ys
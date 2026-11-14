"""Data loader and unchanged training loop, accumulation, validation, and checkpointing."""

import math
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import CFG, DEVICE, SMOKE, WORK_DIR
from .data_preparation import GT, train_obs, train_paths, val_obs
from .dataset import FilamentTrainDataset, collate
from .evaluation import evaluate, summarize
from .inference import run_predictions

# %% [markdown] — notebook cell 21
# ## 5. Training
# Each epoch rebuilds the balanced crop assignments before starting the loader. The last partial batch is retained, and the learning-rate schedule counts optimiser updates after gradient accumulation. Worker processes restart each epoch to receive the new assignments. `FIL_SMOKE=1` deliberately limits training to a small subset; full training covers all `train_obs`.
#
# * AdamW + one-cycle schedule (warm-up then cosine decay), mixed precision on GPU, gradient clipping.
# * `accumulation_steps=1` updates after each batch. For example, `batch_size=2` and `accumulation_steps=4` accumulate up to 8 images per update without keeping all their activations in memory. The final group of each epoch can be smaller and is still applied.
# * Batch losses are weighted by their image counts and normalised by the actual accumulation-group size. Logged losses remain unscaled. Gradients are unscaled and clipped only at update boundaries; the scheduler advances only when AMP does not skip an update. Accumulation does not reproduce large-batch BatchNorm statistics.
# * After every `eval_every` epochs the model is scored on a fixed validation subset (full-frame tiled inference + PQ at the default threshold); the **best-PQ checkpoint** is kept.
# * Set `TRAIN = False` and `CKPT = ".../maskrcnn_best.pt"` to skip training and only evaluate / predict.

# %% Notebook cell 22
import multiprocessing as mp

def make_train_loader(ds, cfg):
    # Python >= 3.14 defaults to 'forkserver' on Linux, which cannot unpickle classes defined in a notebook.
    # 'fork' works on Linux/WSL (workers only run NumPy/OpenCV, never CUDA, so forking is safe).
    use_fork = "fork" in mp.get_all_start_methods()
    workers = cfg.num_workers if use_fork else 0          # Windows/macOS: no fork -> run in the main process
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=False,  # dataset already shuffles crop assignments
        num_workers=workers, collate_fn=collate,
        multiprocessing_context="fork" if (use_fork and workers > 0) else None,
        # Recreate workers each epoch so they see set_epoch() updates to the dataset.
        # Keep the final partial batch: dropping it could remove an image's only crop.
        pin_memory=(DEVICE.type == "cuda"), persistent_workers=False, drop_last=False,
    )

# %% Notebook cell 23
TRAIN = True
CKPT = WORK_DIR / "maskrcnn_best.pt"

val_subset = list(np.random.default_rng(CFG.seed).permutation(val_obs)[:CFG.n_val])

# %% Notebook cell 23
def train_model(model, cfg=CFG):
    if (isinstance(cfg.accumulation_steps, (bool, np.bool_))
            or not isinstance(cfg.accumulation_steps, (int, np.integer))
            or cfg.accumulation_steps < 1):
        raise ValueError("accumulation_steps must be a positive integer.")
    accum_steps = int(cfg.accumulation_steps)
    # Smoke mode deliberately uses a small subset; normal training covers all train_obs.
    epoch_obs = train_obs[:cfg.samples_per_epoch] if SMOKE else train_obs
    ds = FilamentTrainDataset(epoch_obs, GT, train_paths, cfg)
    dl = make_train_loader(ds, cfg)
    updates_per_epoch = math.ceil(len(dl) / accum_steps)
    print(f"Training images: {len(ds.obs)} | requested crops: {cfg.samples_per_epoch} | "
          f"effective crops/epoch: {len(ds)} | batches/epoch: {len(dl)} | "
          f"accumulation steps: {accum_steps} | images/update (max): {cfg.batch_size * accum_steps} | "
          f"planned updates/epoch: {updates_per_epoch}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * updates_per_epoch
    # For short schedules, avoid a one-step warm-up phase (OneCycleLR divides by zero).
    pct_start = max(0.1, 2 / steps) if steps > 2 else 0.1
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=pct_start)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and DEVICE.type == "cuda"))
    hist, val_hist, best = [], [], -1.0
    for ep in range(1, cfg.epochs + 1):
        ds.set_epoch(ep - 1)
        model.train(); t0 = time.time(); run = {}
        opt.zero_grad(set_to_none=True)
        for batch_idx, (imgs, tgts) in enumerate(tqdm(dl, desc=f"epoch {ep}/{cfg.epochs}", leave=False)):
            if batch_idx % accum_steps == 0:
                # drop_last=False: account for both a short final batch and a short final group.
                group_samples = min(accum_steps * cfg.batch_size, len(ds) - batch_idx * cfg.batch_size)
            batch_samples = len(imgs)
            imgs = [i.to(DEVICE, non_blocking=True) for i in imgs]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            model.transform.min_size, model.transform.max_size = (cfg.crop,), cfg.crop
            with torch.autocast(device_type=DEVICE.type, enabled=(cfg.amp and DEVICE.type == "cuda")):
                ld = model(imgs, tgts); loss = sum(ld.values())
            scaler.scale(loss * (batch_samples / group_samples)).backward()
            if (batch_idx + 1) % accum_steps == 0 or batch_idx + 1 == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                previous_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                # AMP reduces the scale if nonfinite gradients caused it to skip opt.step().
                if scaler.get_scale() >= previous_scale:
                    sched.step()
                opt.zero_grad(set_to_none=True)
            # Report the original losses, weighted by images rather than accumulation steps.
            for k, v in ld.items(): run[k] = run.get(k, 0) + float(v.detach()) * batch_samples / len(ds)
            run["total"] = run.get("total", 0) + float(loss.detach()) * batch_samples / len(ds)
        hist.append(dict(epoch=ep, **run))
        msg = f"epoch {ep:3d} | loss {run['total']:.3f} | " + " ".join(f"{k[5:]}={v:.3f}" for k, v in run.items() if k != "total") + f" | {time.time()-t0:.0f}s"
        if ep % cfg.eval_every == 0 or ep == cfg.epochs:
            preds = run_predictions(model, val_subset, train_paths, cfg, desc="validate")
            s = summarize(evaluate(preds, GT, val_subset, cfg=cfg)); val_hist.append(dict(epoch=ep, **s))
            msg += f" | val PQ {s['PQ']:.3f} (SQ {s['SQ']:.3f}, RQ {s['RQ']:.3f})"
            if s["PQ"] > best or not CKPT.exists():
                best = s["PQ"]; torch.save(dict(model=model.state_dict(), cfg=asdict(cfg), epoch=ep, val_pq=best), CKPT); msg += "  <- saved"
        print(msg)
    return pd.DataFrame(hist), pd.DataFrame(val_hist)

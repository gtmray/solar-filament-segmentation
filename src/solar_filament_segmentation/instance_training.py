"""Resumable optimization for the detector and instance-conditioned refiner."""

from __future__ import annotations

import gc
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .instance_config import InstanceConfig
from .instance_detection import (
    InstanceDetectionDataset,
    build_instance_detector,
    collate_instances,
    freeze_detector_batch_norm,
    predict_instances,
)
from .instance_postprocessing import InstanceSelection, score_instances
from .instance_refinement import (
    InstanceRefinementDataset,
    build_instance_refiner,
    refinement_loss,
)
from .metrics import summarize_metrics
from .runtime import Runtime
from .training.early_stopping import EarlyStopping
from .training.ema import ModelEMA
from .utils import atomic_torch_save, cpu_state, restore_rng, rng_state


def load_instance_model(
    path: Path, stage: str, config: InstanceConfig, runtime: Runtime
) -> nn.Module:
    """Load selected weights without downloading pretrained initialization."""
    if stage not in {"detector", "refiner"}:
        raise ValueError("stage must be detector or refiner")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("stage") != stage
        or payload.get("signature") != config.signature()
    ):
        raise ValueError(
            "Checkpoint stage/settings differ from this instance experiment"
        )
    model = (
        build_instance_detector(
            False, config.image_size, config.max_detections
        )
        if stage == "detector"
        else build_instance_refiner(False)
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(runtime.device).eval()


def _refiner_validation(
    model: nn.Module, loader: DataLoader, runtime: Runtime, seed: int
) -> float:
    saved = rng_state(runtime)
    runtime.seed_everything(seed)
    total, count = 0.0, 0
    try:
        with torch.inference_mode():
            for images, targets in loader:
                with runtime.autocast_context():
                    loss = refinement_loss(
                        model(images.to(runtime.device)),
                        targets.to(runtime.device),
                    )
                total += float(loss) * len(images)
                count += len(images)
    finally:
        restore_rng(saved, runtime)
    if count == 0:
        raise ValueError(
            "Refiner checkpoint selection requires validation samples"
        )
    return -total / count


def train_instance_stage(
    stage: str,
    config: InstanceConfig,
    runtime: Runtime,
    repository,
    train_records: pd.DataFrame,
    selection_records: pd.DataFrame,
    directory: Path,
) -> Path:
    """Select EMA checkpoints using only the checkpoint-selection observations.

    Calibration and reporting images never enter this function. The refiner
    uses reproducible synthetic guidance for checkpoint selection; its actual
    utility on detector outputs is measured later during calibration.
    """
    if stage not in {"detector", "refiner"}:
        raise ValueError("stage must be detector or refiner")
    if train_records.empty or selection_records.empty:
        raise ValueError(
            "Training and checkpoint-selection records must be nonempty"
        )
    if set(train_records.filename) & set(selection_records.filename):
        raise ValueError(
            "Training and checkpoint-selection observations overlap"
        )
    directory.mkdir(parents=True, exist_ok=True)
    best_path, last_path = directory / "best.pt", directory / "last.pt"
    saved = (
        torch.load(last_path, map_location="cpu", weights_only=False)
        if config.resume and last_path.exists()
        else None
    )
    if saved and (
        saved["signature"] != config.signature() or saved["stage"] != stage
    ):
        raise ValueError(
            "Resume settings differ from the saved instance experiment"
        )
    if saved and saved["completed"]:
        if not best_path.is_file():
            raise FileNotFoundError(best_path)
        return best_path

    runtime.seed_everything(
        config.seed + config.fold + (100 if stage == "refiner" else 0)
    )
    base = config.base_config()
    is_detector = stage == "detector"
    epochs = config.detector_epochs if is_detector else config.refiner_epochs
    if epochs < 1:
        raise ValueError("The requested stage has zero training epochs")
    model = (
        build_instance_detector(
            config.pretrained and not saved,
            config.image_size,
            config.max_detections,
        )
        if is_detector
        else build_instance_refiner(config.pretrained and not saved)
    ).to(runtime.device)
    if is_detector:
        dataset = InstanceDetectionDataset(
            train_records,
            repository,
            config.image_size,
            True,
            preprocessing_config=base,
            augmentation=config.augmentation,
        )
        batch_size = config.batch_size
        collate_fn = collate_instances
        backbone = list(model.backbone.parameters())
        backbone_ids = {id(p) for p in backbone}
        parameters = [
            {"params": backbone, "lr": config.detector_lr * 0.2},
            {
                "params": [
                    p for p in model.parameters() if id(p) not in backbone_ids
                ],
                "lr": config.detector_lr,
            },
        ]
    else:
        dataset = InstanceRefinementDataset(
            train_records,
            repository,
            config.crop_size,
            config.refiner_samples,
            preprocessing_config=base,
            augmentation=config.augmentation,
        )
        batch_size, collate_fn = config.refiner_batch_size, None
        parameters = model.parameters()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.workers,
        collate_fn=collate_fn,
        pin_memory=runtime.device.type == "cuda",
    )
    validation_loader = None
    if not is_detector:
        validation_loader = DataLoader(
            InstanceRefinementDataset(
                selection_records,
                repository,
                config.crop_size,
                16 if config.smoke else 96,
                preprocessing_config=base,
            ),
            batch_size=batch_size,
            num_workers=0,
        )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.detector_lr if is_detector else config.refiner_lr,
        weight_decay=config.weight_decay,
    )
    updates_per_epoch = math.ceil(len(loader) / config.accumulation)
    total_updates, warmup = epochs * updates_per_epoch, 2 * updates_per_epoch

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_updates - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=runtime.device.type == "cuda" and config.cuda_amp
    )
    ema = ModelEMA(model, 0.99)
    stopping = EarlyStopping(patience=config.patience)
    history: list[dict] = []
    first_epoch = 0
    if saved:
        model.load_state_dict(saved["model"])
        ema.model.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        stopping.load_state_dict(saved["early_stopping"])
        restore_rng(saved["rng"], runtime)
        history, first_epoch = saved["history"], saved["epoch"] + 1
    del saved
    for epoch in range(first_epoch, epochs):
        model.train()
        if is_detector:
            freeze_detector_batch_norm(model)
        elif config.pretrained:
            encoder = getattr(
                getattr(model, "network", model), "encoder", None
            )
            if encoder is not None:
                freeze_detector_batch_norm(encoder)
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for step, (images, targets) in enumerate(
            tqdm(loader, desc=f"{stage} epoch {epoch + 1}/{epochs}")
        ):
            with runtime.autocast_context():
                if is_detector:
                    images = [image.to(runtime.device) for image in images]
                    targets = [
                        {
                            key: value.to(runtime.device)
                            for key, value in target.items()
                        }
                        for target in targets
                    ]
                    loss = sum(model(images, targets).values())
                else:
                    if len(images) == 1:
                        freeze_detector_batch_norm(model)
                    loss = refinement_loss(
                        model(images.to(runtime.device)),
                        targets.to(runtime.device),
                    )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite {stage} loss in epoch {epoch + 1}"
                )
            group_start = step // config.accumulation * config.accumulation
            group_size = min(config.accumulation, len(loader) - group_start)
            scaler.scale(loss / group_size).backward()
            train_loss += float(loss.detach())
            if (step + 1) % config.accumulation == 0 or step + 1 == len(
                loader
            ):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    ema.update(model)
        entry = {
            "epoch": epoch + 1,
            "loss": train_loss / len(loader),
            "score": None,
        }
        if (epoch + 1) % config.val_every == 0 or epoch + 1 == epochs:
            if is_detector:
                rows = []
                for filename in sorted(selection_records.filename.unique()):
                    with runtime.autocast_context():
                        candidates = predict_instances(
                            ema.model,
                            repository.image(filename),
                            runtime.device,
                            config.image_size,
                            preprocessing_config=base,
                        )
                    rows.extend(
                        score_instances(
                            repository,
                            filename,
                            candidates,
                            InstanceSelection(),
                        )
                    )
                summary = summarize_metrics(pd.DataFrame(rows))
                score = summary["macro_pq"]
                entry.update(summary)
            else:
                score = _refiner_validation(
                    ema.model,
                    validation_loader,
                    runtime,
                    config.seed + config.fold + 902,
                )
            entry["score"] = score
            if stopping.update(score, epoch + 1):
                atomic_torch_save(
                    {
                        "state_dict": cpu_state(ema.model),
                        "stage": stage,
                        "epoch": epoch + 1,
                        "score": score,
                        "metric": "macro_pq"
                        if is_detector
                        else "negative_refinement_loss",
                        "config": asdict(config),
                        "signature": config.signature(),
                    },
                    best_path,
                )
        completed = stopping.should_stop or epoch + 1 == epochs
        entry.update(
            best_score=stopping.best_score, best_epoch=stopping.best_epoch
        )
        history.append(entry)
        atomic_torch_save(
            {
                "model": cpu_state(model),
                "ema": cpu_state(ema.model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "early_stopping": stopping.state_dict(),
                "rng": rng_state(runtime),
                "epoch": epoch,
                "history": history,
                "signature": config.signature(),
                "stage": stage,
                "completed": completed,
            },
            last_path,
        )
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        logger.info("{}: {}", stage, entry)
        if completed:
            break
    del model, ema, optimizer
    gc.collect()
    runtime.release_device_cache()
    if not best_path.is_file():
        raise FileNotFoundError(
            "No selected checkpoint was produced for this stage"
        )
    return best_path

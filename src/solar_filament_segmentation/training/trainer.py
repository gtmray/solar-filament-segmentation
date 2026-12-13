"""Fold optimization, validation, EMA selection, and checkpoint resume."""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import FilamentPatchDataset, fold_records
from ..inference import SlidingWindowPredictor
from ..metrics import evaluate_prediction, summarize_metrics
from ..models import build_model
from ..postprocessing import PostprocessConfig, reconstruct_instances
from ..utils import atomic_torch_save, cpu_state, restore_rng, rng_state
from .early_stopping import EarlyStopping
from .ema import ModelEMA
from .losses import FilamentLoss
from .validation import FixedValidationPatches


class FoldTrainer:
    """Train and checkpoint one encoder on a leakage-aware fold.

    Parameters
    ----------
    encoder : str
        Torchvision ResNet encoder identifier.
    fold : int
        Validation fold index.
    config : Config
        Training and inference configuration.
    repository : FilamentRepository
        Image and mask source for training and validation.
    records : pandas.DataFrame
        Annotator records with grouped fold assignments.
    runtime : Runtime
        Shared device, precision, and fallback state.
    checkpoint_dir : str or pathlib.Path
        Experiment subdirectory under the checkpoint root.
    submission_callback : callable, optional
        Called with the current EMA model and one-based epoch every 10 epochs,
        before saving the resumable checkpoint, when run_submission is enabled.
    """

    def __init__(
        self,
        encoder,
        fold,
        config,
        repository,
        records,
        runtime,
        checkpoint_dir,
        *,
        submission_callback=None,
    ):
        self.encoder, self.fold, self.cfg = encoder, fold, config
        self.repo, self.records, self.runtime = repository, records, runtime
        self.submission_callback = submission_callback
        self.directory = (
            Path(checkpoint_dir) / f"{encoder.replace('/', '_')}_fold{fold}"
        )
        self.directory.mkdir(parents=True, exist_ok=True)

    def fit(self):
        """Train or resume the fold, retrying recognized CUDA engine failures once.

        Returns
        -------
        pathlib.Path
            Selected best EMA checkpoint in this fold's checkpoint directory.
        """
        try:
            return self._fit()
        except RuntimeError as error:
            if not self.runtime.enable_cuda_engine_fallback(error, self.cfg):
                raise
        # Retry the fold from its epoch checkpoint, never a half-finished backward
        # pass: gradients, BatchNorm, RNG, optimizer, and EMA are restored together.
        gc.collect()
        self.runtime.release_device_cache()
        return self._fit()

    def _fit(self):
        best_path, last_path = (
            self.directory / "best.pt",
            self.directory / "last.pt",
        )
        self.runtime.seed_everything(self.cfg.seed + self.fold)
        train, val = fold_records(self.records, self.fold, self.cfg)
        dataset = FilamentPatchDataset(train, self.repo, self.cfg)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.workers,
            pin_memory=self.runtime.device.type == "cuda",
            drop_last=True,
        )
        resume_payload = (
            torch.load(last_path, map_location="cpu", weights_only=False)
            if self.cfg.resume and last_path.exists()
            else None
        )
        if resume_payload and resume_payload.get("cuda_runtime"):
            # A previous safe-mode checkpoint must not re-enable the failed backend.
            saved_runtime = resume_payload["cuda_runtime"]
            self.runtime.apply_cuda_runtime(
                {
                    key: self.runtime.state[key] and saved_runtime[key]
                    for key in self.runtime.state
                }
            )
        if (
            resume_payload
            and resume_payload.get("architecture")
            != self.cfg.model_architecture
        ):
            raise ValueError(
                "Resume checkpoint architecture differs from the requested model"
            )
        if resume_payload and resume_payload.get("completed", False):
            if not (best_path.exists()):
                raise ValueError(
                    "Completed fold is missing its selected best checkpoint"
                )
            pd.DataFrame(resume_payload["history"]).to_csv(
                self.directory / "history.csv", index=False
            )
            logger.info("Reusing completed fold checkpoint: {}", best_path)
            return best_path
        model = build_model(
            self.encoder,
            self.cfg.pretrained and resume_payload is None,
            self.cfg.model_architecture,
        ).to(self.runtime.device)
        (self.directory / "model_metadata.json").write_text(
            json.dumps(
                {
                    "architecture": self.cfg.model_architecture,
                    "encoder": self.encoder,
                    "parameters": sum(p.numel() for p in model.parameters()),
                },
                indent=2,
            )
        )
        ema = ModelEMA(model, self.cfg.ema_decay)
        encoder_parameters = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_parameters}
        decoder_parameters = [
            p for p in model.parameters() if id(p) not in encoder_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_parameters, "lr": self.cfg.encoder_lr},
                {"params": decoder_parameters, "lr": self.cfg.decoder_lr},
            ],
            weight_decay=self.cfg.weight_decay,
        )
        updates_per_epoch = math.ceil(len(loader) / self.cfg.accumulation)
        total_updates = updates_per_epoch * self.cfg.epochs
        warmup_updates = max(1, self.cfg.warmup_epochs * updates_per_epoch)

        def lr_factor(step):
            if step < warmup_updates:
                return max(0.01, (step + 1) / warmup_updates)
            progress = (step - warmup_updates) / max(
                1, total_updates - warmup_updates
            )
            return 0.05 + 0.95 * 0.5 * (
                1 + math.cos(math.pi * min(progress, 1))
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.runtime.device.type == "cuda"
            and self.runtime.state["amp_enabled"]
            and not torch.cuda.is_bf16_supported(),
        )
        loss_fn = FilamentLoss(self.cfg)
        val_loader = DataLoader(
            FixedValidationPatches(
                FilamentPatchDataset(val, self.repo, self.cfg),
                self.cfg.validation_patches,
                self.cfg.seed + self.fold,
            ),
            batch_size=self.cfg.batch_size,
            num_workers=0,
        )
        early_stop = EarlyStopping(
            patience=self.cfg.patience,
            min_delta=self.cfg.min_delta,
            enabled=self.cfg.early_stopping,
        )
        start_epoch = 0
        history = []
        if resume_payload:
            model.load_state_dict(resume_payload["model"])
            ema.model.load_state_dict(resume_payload["ema"])
            optimizer.load_state_dict(resume_payload["optimizer"])
            scheduler.load_state_dict(resume_payload["scheduler"])
            scaler.load_state_dict(resume_payload["scaler"])
            start_epoch = resume_payload["epoch"] + 1
            early_stop.load_state_dict(resume_payload["early_stopping"])
            history = resume_payload["history"]
            restore_rng(resume_payload["rng"], self.runtime)
            del resume_payload
        val_files = sorted(val.filename.unique())
        indices = np.linspace(
            0,
            len(val_files) - 1,
            min(len(val_files), self.cfg.checkpoint_val_images),
            dtype=int,
        )
        val_files = [val_files[i] for i in indices]
        for epoch in range(start_epoch, self.cfg.epochs):
            started = time.perf_counter()
            model.train()
            if self.cfg.batch_size == 1:
                # ASPP/global-pooling BatchNorm sees only one value per channel.
                # Accumulation does not increase the microbatch seen by BatchNorm.
                for module in model.modules():
                    if isinstance(
                        module, torch.nn.modules.batchnorm._BatchNorm
                    ):
                        module.eval()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            component_totals = {}
            for step, (images, targets) in enumerate(
                tqdm(
                    loader,
                    desc=f"{self.encoder} fold {self.fold} epoch {epoch + 1}",
                    leave=False,
                )
            ):
                images, targets = (
                    images.to(self.runtime.device, non_blocking=True),
                    targets.to(self.runtime.device, non_blocking=True),
                )
                # The last accumulation group may contain fewer microbatches.
                group_start = (
                    step // self.cfg.accumulation
                ) * self.cfg.accumulation
                group_size = min(
                    self.cfg.accumulation, len(loader) - group_start
                )
                with self.runtime.autocast_context():
                    components = loss_fn.components(model(images), targets)
                    loss = loss_fn.weighted_total(components)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss in epoch {epoch + 1}"
                    )
                scaler.scale(loss / group_size).backward()
                total_loss += float(loss.detach())
                for name, value in components.items():
                    component_totals[name] = component_totals.get(
                        name, 0.0
                    ) + float(value.detach())
                if (step + 1) % self.cfg.accumulation == 0 or step + 1 == len(
                    loader
                ):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                        ema.update(model)
            entry = {
                "epoch": epoch + 1,
                "loss": total_loss / len(loader),
                "pq": None,
                "seconds": time.perf_counter() - started,
                "val_loss": None,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "decoder_lr": optimizer.param_groups[1]["lr"],
                **{
                    f"loss_{name}": value / len(loader)
                    for name, value in component_totals.items()
                },
            }
            if (
                epoch + 1
            ) % self.cfg.val_every == 0 or epoch + 1 == self.cfg.epochs:
                predictor, scores = (
                    SlidingWindowPredictor(ema.model, self.cfg, self.runtime),
                    [],
                )
                for filename in val_files:
                    p = predictor(self.repo.image(filename))
                    scores.extend(
                        evaluate_prediction(
                            self.repo,
                            filename,
                            reconstruct_instances(p, PostprocessConfig()),
                        )
                    )
                summary = summarize_metrics(pd.DataFrame(scores))
                score = summary["macro_pq"]
                entry.update(
                    {f"val_{key}": value for key, value in summary.items()}
                )
                validation_totals, validation_count = {}, 0
                with torch.inference_mode():
                    for images, targets in val_loader:
                        with self.runtime.autocast_context():
                            components = loss_fn.components(
                                ema.model(images.to(self.runtime.device)),
                                targets.to(self.runtime.device),
                            )
                        count = images.shape[0]
                        validation_count += count
                        for name, value in components.items():
                            validation_totals[name] = (
                                validation_totals.get(name, 0.0)
                                + float(value) * count
                            )
                averaged = {
                    name: value / validation_count
                    for name, value in validation_totals.items()
                }
                entry["val_loss"] = loss_fn.weighted_total(averaged)
                entry.update(
                    {
                        f"val_loss_{name}": value
                        for name, value in averaged.items()
                    }
                )
                entry["pq"] = score
                if early_stop.update(score, epoch + 1):
                    atomic_torch_save(
                        {
                            "state_dict": cpu_state(ema.model),
                            "architecture": self.cfg.model_architecture,
                            "cuda_runtime": dict(self.runtime.state),
                            "encoder": self.encoder,
                            "fold": self.fold,
                            "epoch": epoch + 1,
                            "pq": score,
                            "config": asdict(self.cfg),
                        },
                        best_path,
                    )
            stop_reason = (
                "early_stopping"
                if early_stop.should_stop
                else "max_epochs"
                if epoch + 1 == self.cfg.epochs
                else None
            )
            entry.update(
                best_pq=(
                    early_stop.best_score if early_stop.best_epoch else None
                ),
                best_epoch=early_stop.best_epoch,
                stale_validations=early_stop.stale,
                stop_reason=stop_reason,
            )
            history.append(entry)
            completed = stop_reason is not None
            if (
                self.cfg.run_submission
                and self.submission_callback is not None
                and (epoch + 1) % 10 == 0
            ):
                self.submission_callback(ema.model, epoch + 1)
            atomic_torch_save(
                {
                    "model": cpu_state(model),
                    "ema": cpu_state(ema.model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "architecture": self.cfg.model_architecture,
                    "encoder": self.encoder,
                    "config": asdict(self.cfg),
                    "cuda_runtime": dict(self.runtime.state),
                    "early_stopping": early_stop.state_dict(),
                    "stop_reason": stop_reason,
                    "history": history,
                    "rng": rng_state(self.runtime),
                    "completed": completed,
                },
                last_path,
            )
            pd.DataFrame(history).to_csv(
                self.directory / "history.csv", index=False
            )
            logger.info(f"{self.encoder} fold {self.fold}: {entry}")
            if completed:
                logger.info(
                    f"Stopped ({stop_reason}): best EMA PQ={early_stop.best_score:.5f} "
                    f"at epoch {early_stop.best_epoch}; "
                    f"stale validations={early_stop.stale}/{self.cfg.patience}. "
                    f"Inference checkpoint: {best_path}"
                )
                break
        del model, ema, optimizer, scheduler, scaler
        gc.collect()
        self.runtime.release_device_cache()
        if not (best_path.exists()):
            raise ValueError("No selected checkpoint exists.")
        return best_path

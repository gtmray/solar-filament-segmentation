"""Overlapping tile inference and fingerprinted disk-backed ensembles."""

from __future__ import annotations

import csv
import gc
import itertools
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .data import normalize_gray
from .models import build_model
from .models.registry import CUSTOM_ARCHITECTURE, SMP_ARCHITECTURES


class SlidingWindowPredictor:
    """Blend full-frame predictions from native-resolution overlapping tiles.

    Parameters
    ----------
    model : torch.nn.Module
        Three-head segmentation network already on the configured device.
    config : Config
        Tile geometry, batch size, and test-time augmentation settings.
    runtime : Runtime
        Explicit device, precision, and CUDA recovery state.
    """

    def __init__(self, model, config, runtime):
        self.runtime = runtime
        self.model, self.cfg = model.eval(), config

    def __call__(self, image, *, normalized=False):
        try:
            return self._predict(image, normalized=normalized)
        except RuntimeError as error:
            if not self.runtime.enable_cuda_engine_fallback(error, self.cfg):
                raise
        # Leave the exception scope first so the failed call's tensors are freed.
        gc.collect()
        self.runtime.release_device_cache()
        return self._predict(image, normalized=normalized)

    @torch.inference_mode()
    def _predict(self, image, *, normalized=False):
        original_shape = image.shape
        if self.cfg.profile == "smoke" and not normalized:
            image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        if not normalized:
            image = normalize_gray(image, self.cfg)
        h, w = image.shape
        size, stride = (
            self.cfg.tile_size,
            self.cfg.tile_size - self.cfg.overlap,
        )
        image = np.pad(
            image,
            ((0, max(0, size - h)), (0, max(0, size - w))),
            mode="reflect",
        )
        hp, wp = image.shape

        def starts(length):
            return sorted(
                set(
                    list(range(0, max(length - size, 0) + 1, stride))
                    + [length - size]
                )
            )

        locations = list(itertools.product(starts(hp), starts(wp)))
        window = np.maximum(
            np.outer(np.hanning(size), np.hanning(size)), 0.05
        ).astype(np.float32)
        output, denominator = (
            np.zeros((3, hp, wp), np.float32),
            np.zeros((hp, wp), np.float32),
        )
        flips = [(), (-1,), (-2,), (-2, -1)] if self.cfg.tta_flips else [()]
        for start in range(0, len(locations), self.cfg.inference_batch_size):
            batch_locations = locations[
                start : start + self.cfg.inference_batch_size
            ]
            patches = np.stack(
                [image[y : y + size, x : x + size] for y, x in batch_locations]
            )[:, None]
            batch = (
                torch.from_numpy(np.ascontiguousarray((patches - 0.5) / 0.25))
                .float()
                .to(self.runtime.device)
            )
            probabilities = None
            for dims in flips:
                augmented = batch.flip(dims) if dims else batch
                with self.runtime.autocast_context():
                    p = self.model(augmented).float().sigmoid()
                p = p.flip(dims) if dims else p
                probabilities = (
                    p if probabilities is None else probabilities + p
                )
            probabilities = (probabilities / len(flips)).cpu().numpy()
            for p, (y, x) in zip(probabilities, batch_locations, strict=True):
                output[:, y : y + size, x : x + size] += p * window
                denominator[y : y + size, x : x + size] += window
        output = (output / denominator.clip(min=1e-8)[None])[:, :h, :w]
        if output.shape[1:] != original_shape:
            output = np.stack(
                [
                    cv2.resize(
                        p, original_shape[::-1], interpolation=cv2.INTER_LINEAR
                    )
                    for p in output
                ]
            )
        if not (
            output.shape == (3, *original_shape) and np.isfinite(output).all()
        ):
            raise ValueError(
                "Tiled inference produced invalid geometry or nonfinite probabilities"
            )
        return output


def load_checkpoint(path, runtime):
    """Load a trusted local checkpoint without downloading pretrained weights.

    Parameters
    ----------
    path : str or pathlib.Path
        Trusted local best checkpoint containing architecture and EMA weights.
    runtime : Runtime
        Device and precision settings; saved CUDA fallback flags are respected.

    Returns
    -------
    tuple of torch.nn.Module, dict
        Model in evaluation mode and the checkpoint metadata.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    architecture = payload.get("architecture")
    if architecture not in {
        CUSTOM_ARCHITECTURE,
        *(f"smp_{key}" for key in SMP_ARCHITECTURES),
    }:
        raise ValueError(
            f"Unsupported checkpoint architecture: {architecture!r}"
        )
    if payload.get("cuda_runtime"):
        saved_runtime = payload["cuda_runtime"]
        runtime.apply_cuda_runtime(
            {
                key: runtime.state[key] and saved_runtime[key]
                for key in runtime.state
            }
        )
    model = build_model(payload["encoder"], False, architecture)
    model.load_state_dict(payload["state_dict"])
    return model.to(runtime.device).eval(), payload


def average_checkpoints_to_cache(
    paths, files, output_dir, config, repository, runtime, test=False
):
    """Stream model ensembles to per-image NumPy caches with atomic completion.

    Parameters
    ----------
    paths : list of pathlib.Path
        Selected checkpoints allowed to predict this subset.
    files : list of str or pathlib.Path
        Train filenames or absolute test image paths.
    output_dir : pathlib.Path
        Probability cache directory specific to this checkpoint ensemble.
    config : Config
        Tile geometry, batching, and augmentation settings.
    repository : FilamentRepository
        Training image source; unused when test is true.
    runtime : Runtime
        Shared device, precision, and fallback state.
    test : bool
        Whether to read paths from the unlabeled test directory.

    Returns
    -------
    dict
        Mapping from image filename to completed float16 probability cache path.
    """
    if not paths:
        raise ValueError("At least one ensemble checkpoint is required")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = {Path(f).name: output_dir / f"{Path(f).stem}.npy" for f in files}
    pending = [f for f in files if not mapping[Path(f).name].exists()]
    for model_index, checkpoint in enumerate(paths):
        if not pending:
            break
        model, _ = load_checkpoint(checkpoint, runtime)
        predictor = SlidingWindowPredictor(model, config, runtime)
        detector = None
        if config.candidate_mode == "yolo":
            from .models.candidates import (
                CandidatePredictor,
                detector_checkpoint,
                yolo_class,
            )

            detector_path = detector_checkpoint(checkpoint)
            if not detector_path.is_file():
                raise FileNotFoundError(
                    f"Train this fold's YOLO detector first: {detector_path}"
                )
            detector = yolo_class()(str(detector_path))
            predictor = CandidatePredictor(
                predictor, detector, config, runtime
            )
        for source in tqdm(
            pending,
            desc=f"Ensemble {model_index + 1}/{len(paths)}",
            leave=False,
        ):
            destination = mapping[Path(source).name]
            temporary = destination.with_suffix(".partial.npy")
            image = (
                cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                if test
                else repository.image(str(source))
            )
            if image is None or image.shape != (2048, 2048):
                raise ValueError(f"Invalid input image: {source}")
            started = time.perf_counter()
            p = predictor(image)
            seconds = time.perf_counter() - started
            timing_path = output_dir / "prediction_timings.csv"
            new_file = not timing_path.exists()
            with timing_path.open("a", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["filename", "checkpoint", "seconds", "device"],
                )
                if new_file:
                    writer.writeheader()
                writer.writerow(
                    dict(
                        filename=Path(source).name,
                        checkpoint=str(checkpoint),
                        seconds=seconds,
                        device=str(runtime.device),
                    )
                )
            if model_index:
                with temporary.open("rb") as stream:
                    previous = np.load(stream).astype(np.float32)
                p = (previous * model_index + p) / (model_index + 1)
            with temporary.open("wb") as stream:
                np.save(stream, p.astype(np.float16))
            if model_index + 1 == len(paths):
                temporary.replace(destination)
        del predictor, model, detector
        gc.collect()
        runtime.release_device_cache()
    return mapping

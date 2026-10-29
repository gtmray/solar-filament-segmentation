"""Explicit orchestration for the notebook's training-to-submission workflow."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import cv2
import pandas as pd
import torch
from loguru import logger

from .config import Config
from .data import FilamentRepository, assign_folds, audit_dataset, fold_records
from .evaluation import calibrate
from .inference import SlidingWindowPredictor, average_checkpoints_to_cache
from .models.registry import expand_models, model_name
from .postprocessing import PostprocessConfig
from .runtime import Runtime
from .submission import (
    EmptySubmissionError,
    write_prediction_submission,
    write_submission,
)
from .training import FoldTrainer
from .utils import file_sha256
from .viz import (
    plot_dataset,
    plot_evaluation,
    plot_patches,
    plot_training,
)


@dataclass
class Experiment:
    """Carry prepared data, runtime, and artifact paths for one experiment."""

    config: Config
    runtime: Runtime
    repository: FilamentRepository
    records: pd.DataFrame
    observations: pd.DataFrame
    test_paths: list[Path]
    run_dir: Path
    checkpoint_dir: Path
    diagram_dir: Path
    annotation_hash: str

    def checkpoints(self) -> list[Path]:
        """Return expected best EMA paths, rejecting missing checkpoints."""
        paths = [
            self.checkpoint_dir / f"{encoder}_fold{fold}" / "best.pt"
            for fold in self.config.folds
            for encoder in self.config.encoders
        ]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Train this configuration first. Missing: {missing}"
            )
        return paths

    def fingerprint(self) -> str:
        """Fingerprint checkpoint bytes to invalidate stale probability caches."""
        paths = self.checkpoints()
        if self.config.candidate_mode == "yolo":
            from .models.candidates import detector_checkpoint

            paths += [detector_checkpoint(path) for path in paths.copy()]
        return hashlib.sha256(
            "".join(file_sha256(path) for path in paths).encode()
        ).hexdigest()[:12]


def locate_data(explicit: str) -> Path:
    """Locate an extracted MAGFiLO dataset locally or in Kaggle input mounts.

    Parameters
    ----------
    explicit : str
        Dataset path, or an empty string for automatic discovery.

    Returns
    -------
    pathlib.Path
        Resolved dataset root containing the training annotation JSON.
    """
    candidates = (
        [Path(explicit).expanduser()]
        if explicit
        else [
            Path.cwd() / "MAGFiLO_1.0_Kaggle_2026",
            Path.cwd().parent / "MAGFiLO_1.0_Kaggle_2026",
        ]
    )
    if not explicit and Path("/kaggle/input").exists():
        candidates += [
            p.parent.parent
            for p in Path("/kaggle/input").rglob(
                "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
            )
        ]
    for candidate in candidates:
        if (
            candidate / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
        ).is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Pass --data-root pointing to the extracted MAGFiLO_1.0_Kaggle_2026 directory"
    )


def prepare(config: Config, device: str | None = None) -> Experiment:
    """Audit data, assign grouped folds, and record a reproducible run identity.

    Parameters
    ----------
    config : Config
        Validated configuration, usually built with ``Config.from_profile``.
    device : str, optional
        Explicit PyTorch device. Automatically selected when omitted.

    Returns
    -------
    Experiment
        Data and paths shared explicitly by pipeline stages.
    """
    if len(config.models) > 1:
        raise ValueError(
            "Use run() or execute_stage() to execute a model suite"
        )
    config = expand_models(config)[0]
    cv2.setNumThreads(0)
    runtime = Runtime(config, device)
    runtime.seed_everything(config.seed)
    data_root = locate_data(config.data_root)
    annotation_hash = file_sha256(
        data_root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    )
    signature = asdict(config) | {"annotation_sha256": annotation_hash}
    for name in (
        "output_root",
        "checkpoint_root",
        "diagram_root",
        "data_root",
        "resume",
        "run_training",
        "run_submission",
    ):
        signature.pop(name)
    run_hash = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()[:10]
    run_name = f"{model_name(config)}_{config.profile}_{run_hash}"
    run_dir = Path(config.output_root).expanduser() / run_name
    checkpoint_dir = Path(config.checkpoint_root).expanduser() / run_name
    diagram_dir = Path(config.diagram_root).expanduser() / run_name
    for path in (run_dir, checkpoint_dir, diagram_dir):
        path.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(config.output_root).expanduser()
        / f"mask_cache_{annotation_hash[:10]}"
    )
    repository = FilamentRepository(data_root, cache_dir)
    records, observations, test_paths = audit_dataset(repository)
    records, observations = assign_folds(records, observations, config)
    observations.to_csv(run_dir / "fold_assignments.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "torchvision",
                "numpy",
                "pandas",
                "scipy",
                "scikit-image",
                "pycocotools",
            )
        },
        "annotation_sha256": annotation_hash,
        "device": str(runtime.device),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_runtime": dict(runtime.state),
    }
    for package in ("segmentation-models-pytorch", "timm", "ultralytics"):
        with suppress(importlib.metadata.PackageNotFoundError):
            environment["packages"][package] = importlib.metadata.version(
                package
            )
    (run_dir / "environment.json").write_text(
        json.dumps(environment, indent=2)
    )
    logger.info(
        "Profile: {} | device: {} | run: {}",
        config.profile,
        runtime.device,
        run_name,
    )
    logger.info(
        "Data: {} observations, {} annotation sets, {} test images",
        len(observations),
        len(records),
        len(test_paths),
    )
    return Experiment(
        config,
        runtime,
        repository,
        records,
        observations,
        test_paths,
        run_dir,
        checkpoint_dir,
        diagram_dir,
        annotation_hash,
    )


def train(experiment: Experiment) -> list[Path]:
    """Train every requested encoder/fold and save data and training diagrams.

    Parameters
    ----------
    experiment : Experiment
        Prepared data, configuration, runtime, and output paths.

    Returns
    -------
    list of pathlib.Path
        Selected best EMA checkpoint for every encoder and fold.
    """
    e = experiment
    if e.config.candidate_mode == "yolo":
        from .models.candidates import yolo_class

        yolo_class()
    plot_dataset(e.repository, e.observations, e.diagram_dir)
    plot_patches(e.repository, e.records, e.config, e.diagram_dir)
    for fold in e.config.folds:
        for encoder in e.config.encoders:
            checkpoint = FoldTrainer(
                encoder,
                fold,
                e.config,
                e.repository,
                e.records,
                e.runtime,
                e.checkpoint_dir,
                submission_callback=partial(submit_epoch, e, encoder, fold),
            ).fit()
            if e.config.candidate_mode == "yolo":
                from .models.candidates import train_detector

                train_detector(e, fold, checkpoint)
    paths = e.checkpoints()
    plot_training(paths, e.diagram_dir)
    if e.config.candidate_mode == "yolo":
        from .viz.training import plot_detector_training

        plot_detector_training(paths, e.diagram_dir)
    logger.info("Ready: {} selected EMA checkpoints", len(paths))
    return paths


def submit_epoch(experiment, encoder, fold, model, epoch) -> Path | None:
    """Export the current fold's EMA weights without waiting for calibration."""
    e = experiment
    selected = (
        e.test_paths[: e.config.max_test_images]
        if e.config.max_test_images
        else e.test_paths
    )
    prefix = (
        "smoke_submission" if e.config.profile == "smoke" else "submission"
    )
    suffix = "_DO_NOT_SUBMIT" if e.config.profile == "smoke" else ""
    output = (
        e.run_dir
        / "epoch_submissions"
        / f"{encoder.replace('/', '_')}_fold{fold}"
        / f"{prefix}_{model_name(e.config)}_{epoch}{suffix}.csv"
    )
    logger.info(
        "Epoch {}: exporting current EMA for {} fold {} to {}",
        epoch,
        model_name(e.config),
        fold,
        output,
    )
    predictor = SlidingWindowPredictor(model, e.config, e.runtime)

    def predictions():
        for source in sorted(selected):
            image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (2048, 2048):
                raise ValueError(f"Invalid input image: {source}")
            yield source.name, predictor(image)

    params = PostprocessConfig()
    try:
        audit = write_prediction_submission(
            predictions(),
            params,
            output,
            allow_empty=e.config.profile == "smoke",
        )
    except EmptySubmissionError:
        logger.warning(
            "Epoch {}: no filaments predicted for {} fold {}; continuing training without a CSV",
            epoch,
            model_name(e.config),
            fold,
        )
        return None
    if set(audit.filename) != {p.name for p in selected}:
        raise ValueError("Epoch submission did not process every test image")
    (output.with_name(f"{output.stem}_manifest.json")).write_text(
        json.dumps(
            {
                "profile": e.config.profile,
                "model": model_name(e.config),
                "encoder": encoder,
                "fold": fold,
                "epoch": epoch,
                "weights": "current_ema",
                "candidate_mode": "full_frame",
                "postprocessing": asdict(params),
                "calibrated": False,
                "test_images": len(audit),
                "submission_rows": int(audit.predicted_instances.sum()),
                "csv_sha256": file_sha256(output),
            },
            indent=2,
        )
    )
    logger.info("Epoch {} CSV ready: {}", epoch, output)
    return output


def evaluate(experiment: Experiment) -> PostprocessConfig:
    """Generate OOF maps, calibrate reconstruction, and save holdout diagrams.

    Parameters
    ----------
    experiment : Experiment
        Prepared experiment with trained checkpoints.

    Returns
    -------
    PostprocessConfig
        OOF-selected reconstruction settings, also written to disk.
    """
    e = experiment
    validate_reporting_folds(e.config)
    paths = e.checkpoints()
    oof_dir = e.run_dir / f"oof_{e.fingerprint()}"
    oof_paths = {}
    for fold in e.config.folds:
        _, val = fold_records(e.records, fold, e.config)
        selected = [p for p in paths if p.parent.name.endswith(f"_fold{fold}")]
        oof_paths.update(
            average_checkpoints_to_cache(
                selected,
                sorted(val.filename.unique()),
                oof_dir,
                e.config,
                e.repository,
                e.runtime,
            )
        )
    params, summary, metrics = calibrate(
        e.repository, e.observations, oof_paths, e.config, e.run_dir
    )
    (e.run_dir / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "checkpoint_fingerprint": e.fingerprint(),
                "holdout_summary": summary,
                "postprocessing": asdict(params),
                "model": model_name(e.config),
                "profile": e.config.profile,
            },
            indent=2,
        )
    )
    plot_evaluation(e.repository, metrics, oof_paths, params, e.diagram_dir)
    return params


def submit(experiment: Experiment) -> Path:
    """Export test predictions using calibration locked to the selected checkpoints.

    Parameters
    ----------
    experiment : Experiment
        Prepared experiment with trained checkpoints and matching calibration.

    Returns
    -------
    pathlib.Path
        Verified submission CSV; smoke outputs are explicitly labeled.
    """
    e = experiment
    fingerprint = e.fingerprint()
    manifest_path = e.run_dir / "evaluation_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Run evaluate for this configuration before submit"
        )
    calibration = json.loads(manifest_path.read_text())
    if calibration["checkpoint_fingerprint"] != fingerprint:
        raise ValueError(
            "Checkpoints changed; run evaluate again before submit"
        )
    params = PostprocessConfig(**calibration["postprocessing"])
    selected = (
        e.test_paths[: e.config.max_test_images]
        if e.config.max_test_images
        else e.test_paths
    )
    started = time.perf_counter()
    probabilities = average_checkpoints_to_cache(
        e.checkpoints(),
        selected,
        e.run_dir / f"test_{fingerprint}",
        e.config,
        e.repository,
        e.runtime,
        test=True,
    )
    name = submission_filename(e.config)
    output = e.run_dir / name
    audit = write_submission(
        probabilities, params, output, allow_empty=e.config.profile == "smoke"
    )
    if set(audit.filename) != {p.name for p in selected}:
        raise ValueError(
            "Submission did not process every selected test image"
        )
    manifest = {
        "profile": e.config.profile,
        "model": model_name(e.config),
        "architecture": e.config.model_architecture,
        "candidate_mode": e.config.candidate_mode,
        "checkpoint_fingerprint": fingerprint,
        "checkpoints": [str(path.resolve()) for path in e.checkpoints()],
        "postprocessing": asdict(params),
        "test_images": len(audit),
        "submission_rows": int(audit.predicted_instances.sum()),
        "zero_detection_images": int((audit.predicted_instances == 0).sum()),
        "test_wall_seconds_this_execution": time.perf_counter() - started,
        "runtime_includes_cache_hits": True,
        "csv_sha256": file_sha256(output),
        "holdout_summary": calibration["holdout_summary"],
        "annotation_sha256": e.annotation_hash,
    }
    timing_path = e.run_dir / f"test_{fingerprint}" / "prediction_timings.csv"
    if timing_path.is_file():
        timings = pd.read_csv(timing_path).drop_duplicates(
            ["filename", "checkpoint"], keep="last"
        )
        counts = timings.groupby("filename").checkpoint.nunique()
        complete = counts[counts == len(e.checkpoints())].index
        totals = (
            timings[timings.filename.isin(complete)]
            .groupby("filename")
            .seconds.sum()
        )
        if len(totals):
            manifest["uncached_prediction_seconds_per_image"] = float(
                totals.mean()
            )
            manifest["uncached_prediction_images_measured"] = len(totals)
            manifest["timing_scope"] = (
                "All checkpoint forwards, preprocessing, TTA, and proposals; excludes weight loading, disk I/O and RLE encoding."
            )
    parameter_counts = []
    for checkpoint in e.checkpoints():
        metadata = checkpoint.parent / "model_metadata.json"
        if metadata.is_file():
            parameter_counts.append(
                json.loads(metadata.read_text())["parameters"]
            )
    if len(parameter_counts) == len(e.checkpoints()):
        manifest["segmentation_ensemble_parameters"] = sum(parameter_counts)
    (e.run_dir / f"{output.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    logger.info(
        "CSV: {} | images: {} | instances: {}",
        output,
        len(audit),
        manifest["submission_rows"],
    )
    if e.config.profile == "smoke":
        logger.info(
            "SMOKE ARTIFACT ONLY. Train a real profile before uploading a submission."
        )
    return output


def run(config: Config, device: str | None = None):
    """Run training, OOF calibration, and optional test export in sequence.

    Parameters
    ----------
    config : Config
        Experiment settings, including optional training/submission switches.
    device : str, optional
        Explicit device; selected automatically if omitted.

    Returns
    -------
    Experiment
        Completed experiment with paths to reports, weights, and diagrams.
    """
    if len(config.models) > 1:
        return execute_stage(config, device, "run")
    validate_reporting_folds(config)
    experiment = prepare(config, device)
    if config.run_training:
        train(experiment)
    evaluate(experiment)
    if config.run_submission:
        submit(experiment)
    return experiment


def submission_filename(config):
    """Keep incomplete smoke exports unmistakable while naming every model."""
    prefix = "smoke_submission" if config.profile == "smoke" else "submission"
    suffix = "_DO_NOT_SUBMIT" if config.profile == "smoke" else ""
    return f"{prefix}_{model_name(config)}{suffix}.csv"


def execute_stage(config, device=None, stage="run"):
    """Execute selected models sequentially, keeping failures visible to the CLI."""
    if stage not in {"run", "train", "evaluate", "submit"}:
        raise ValueError(f"Unknown pipeline stage {stage}")
    if stage in {"run", "evaluate"}:
        validate_reporting_folds(config)
    experiments = []
    for selected in expand_models(config):
        if stage == "run":
            experiment = run(selected, device)
        else:
            experiment = prepare(selected, device)
            globals()[stage](experiment)
        experiments.append(experiment)
        if len(config.models) > 1 and stage in {"run", "evaluate", "submit"}:
            from .viz.comparison import write_comparison

            write_comparison(experiments, config)
    if config.ensemble and stage in {"run", "evaluate", "submit"}:
        from .ensemble import run_ensemble
        from .viz.comparison import write_comparison

        combined = run_ensemble(experiments, config, stage)
        write_comparison([*experiments, combined], config)
    return experiments


def validate_reporting_folds(config):
    """Reject impossible calibration/reporting selections before long training."""
    if config.profile != "smoke" and (
        0 not in config.folds or len(config.folds) < 2
    ):
        raise ValueError(
            "Evaluation needs fold 0 plus at least one other fold for separate calibration/reporting."
        )

"""Mask R-CNN, per-instance refinement, PQ calibration, and competition export."""

from __future__ import annotations

import gc
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import click
import cv2
import numpy as np
import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm

from .data import FilamentRepository, assign_folds, audit_dataset, fold_records
from .data.augmentation import AUGMENTATION_RECIPES
from .evaluation import metric_intervals
from .instance_config import InstanceConfig
from .instance_detection import predict_instances
from .instance_postprocessing import (
    INSTANCE_POSTPROCESSING_VERSION,
    InstanceSelection,
    candidate_rles,
    export_instances,
    load_candidates,
    save_candidates,
    score_instances,
)
from .instance_refinement import refine_instances
from .instance_training import load_instance_model, train_instance_stage
from .logging_config import logging_session
from .metrics import summarize_metrics
from .pipeline import locate_data
from .runtime import Runtime
from .utils import file_sha256


@dataclass
class InstanceExperiment:
    """Carry the data partitions and paths for one independent fold experiment."""

    config: InstanceConfig
    runtime: Runtime
    repository: FilamentRepository
    training: pd.DataFrame
    selection: pd.DataFrame
    calibration_files: list[str]
    reporting_files: list[str]
    test_paths: list[Path]
    directory: Path
    checkpoints: Path


def partition_validation(
    validation: pd.DataFrame,
    config: InstanceConfig,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Reserve separate month groups for checkpoint selection, tuning, and reporting."""
    if config.smoke:
        files = sorted(validation.filename.unique())[:1]
        return validation[validation.filename.isin(files)], files, files
    observations = validation.drop_duplicates("filename").copy()
    observations["month"] = observations.timestamp.dt.strftime("%Y-%m")
    months = sorted(observations.month.unique())
    if len(months) < 3:
        raise ValueError(
            "Need at least three held-out month groups for selection/calibration/reporting"
        )
    rng = np.random.default_rng(config.seed + config.fold)
    rng.shuffle(months)
    selection_months, selected = [], 0
    for month in months[:-2]:
        selection_months.append(month)
        selected += int((observations.month == month).sum())
        if selected >= config.selection_images:
            break
    remaining = months[len(selection_months) :]
    calibration_months = remaining[: max(1, len(remaining) // 2)]
    report_months = remaining[len(calibration_months) :]

    def files_for(groups: list[str]) -> list[str]:
        return sorted(
            observations.loc[observations.month.isin(groups), "filename"]
        )

    selection_files = files_for(selection_months)
    return (
        validation[validation.filename.isin(selection_files)].reset_index(
            drop=True
        ),
        files_for(calibration_months),
        files_for(report_months),
    )


def prepare_instance_experiment(
    config: InstanceConfig, device: str | None
) -> InstanceExperiment:
    """Audit masks and persist reproducible, temporally grouped data roles."""
    base = config.base_config()
    runtime = Runtime(base, device)
    runtime.seed_everything(config.seed + config.fold)
    cv2.setNumThreads(0)
    root = locate_data(config.data_root)
    annotation_hash = file_sha256(
        root / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
    )
    identity = {
        **config.signature(),
        "annotations": annotation_hash,
        "preprocessing": base.preprocessing_version,
    }
    run_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:10]
    name = f"instances_{'smoke' if config.smoke else 'competition'}_{run_hash}"
    directory, checkpoints = (
        Path(config.output_root) / name,
        Path(config.checkpoint_root) / name,
    )
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    repository = FilamentRepository(
        root, Path(config.output_root) / f"mask_cache_{annotation_hash[:10]}"
    )
    records, observations, test_paths = audit_dataset(repository)
    records, observations = assign_folds(records, observations, base)
    training, validation = fold_records(records, config.fold, base)
    selection, calibration, reporting = partition_validation(
        validation, config
    )
    roles = observations.copy()
    roles["role"] = "embargo_or_unused"
    roles.loc[roles.filename.isin(training.filename), "role"] = "training"
    for role, files in (
        ("checkpoint_selection", selection.filename),
        ("calibration", calibration),
        ("reporting", reporting),
    ):
        roles.loc[roles.filename.isin(files), "role"] = role
    roles.to_csv(directory / "data_roles.csv", index=False)
    (directory / "config.json").write_text(
        json.dumps(asdict(config), indent=2)
    )
    (directory / "environment.json").write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "python": platform.python_version(),
                "device": str(runtime.device),
                "gpu": torch.cuda.get_device_name(runtime.device)
                if runtime.device.type == "cuda"
                else None,
                "gpu_memory_gb": torch.cuda.get_device_properties(
                    runtime.device
                ).total_memory
                / 2**30
                if runtime.device.type == "cuda"
                else None,
            },
            indent=2,
        )
    )
    logger.info(
        "Instance experiment: {} ({} train / {} selection / {} calibration / {} report images)",
        directory,
        training.filename.nunique(),
        selection.filename.nunique(),
        len(calibration),
        len(reporting),
    )
    if config.smoke:
        logger.warning(
            "SMOKE ONLY: partitions overlap; scores have no performance meaning"
        )
        test_paths = test_paths[:2]
    return InstanceExperiment(
        config,
        runtime,
        repository,
        training,
        selection,
        calibration,
        reporting,
        test_paths,
        directory,
        checkpoints,
    )


def checkpoint_fingerprint(experiment: InstanceExperiment) -> str:
    """Invalidate prediction caches and calibration whenever selected weights change."""
    stages = ["detector"] + (
        ["refiner"] if experiment.config.refiner_epochs else []
    )
    hashes = [
        file_sha256(experiment.checkpoints / stage / "best.pt")
        for stage in stages
    ]
    return hashlib.sha256("".join(hashes).encode()).hexdigest()[:16]


def train(experiment: InstanceExperiment) -> None:
    """Train the detector, then the optional refiner on identical allowed observations."""
    stages = ["detector"] + (
        ["refiner"] if experiment.config.refiner_epochs else []
    )
    for stage in stages:
        train_instance_stage(
            stage,
            experiment.config,
            experiment.runtime,
            experiment.repository,
            experiment.training,
            experiment.selection,
            experiment.checkpoints / stage,
        )


def _cache_validation(
    experiment: InstanceExperiment, fingerprint: str
) -> dict[bool, dict[str, Path]]:
    config, runtime = experiment.config, experiment.runtime
    detector = load_instance_model(
        experiment.checkpoints / "detector/best.pt",
        "detector",
        config,
        runtime,
    )
    refiner = (
        load_instance_model(
            experiment.checkpoints / "refiner/best.pt",
            "refiner",
            config,
            runtime,
        )
        if config.refiner_epochs
        else None
    )
    caches: dict[bool, dict[str, Path]] = {False: {}}
    if refiner is not None:
        caches[True] = {}
    files = sorted(
        set(experiment.calibration_files + experiment.reporting_files)
    )
    base = config.base_config()
    for filename in tqdm(files, desc="Cache held-out instance predictions"):
        raw = experiment.repository.image(filename)
        path = (
            experiment.directory
            / "predictions"
            / fingerprint
            / "coarse"
            / f"{Path(filename).stem}.npz"
        )
        if not path.is_file():
            with runtime.autocast_context():
                candidates = predict_instances(
                    detector,
                    raw,
                    runtime.device,
                    config.image_size,
                    preprocessing_config=base,
                )
            save_candidates(path, candidates)
        caches[False][filename] = path
        if refiner is not None:
            refined_path = path.parent.parent / "refined" / path.name
            if not refined_path.is_file():
                with runtime.autocast_context():
                    refined = refine_instances(
                        refiner,
                        raw,
                        load_candidates(path),
                        runtime.device,
                        config.crop_size,
                        preprocessing_config=base,
                    )
                save_candidates(refined_path, refined)
            caches[True][filename] = refined_path
    del detector, refiner
    gc.collect()
    runtime.release_device_cache()
    return caches


def _score_cache(
    experiment: InstanceExperiment,
    cache: dict[str, Path],
    files: list[str],
    params: InstanceSelection,
) -> pd.DataFrame:
    rows = []
    for filename in files:
        rows.extend(
            score_instances(
                experiment.repository,
                filename,
                load_candidates(cache[filename]),
                params,
            )
        )
    return pd.DataFrame(rows)


def calibrate_instances(
    experiment: InstanceExperiment, caches: dict[bool, dict[str, Path]]
) -> tuple[InstanceSelection, pd.DataFrame]:
    """Choose mask source and thresholds using only the dedicated calibration set."""
    candidates = [
        InstanceSelection(
            score_threshold=score, mask_threshold=mask, use_refiner=refined
        )
        for refined in caches
        for score in (0.15, 0.3, 0.5, 0.7)
        for mask in (0.35, 0.5, 0.65)
    ]
    if experiment.config.smoke:
        candidates = [
            InstanceSelection(use_refiner=refined) for refined in caches
        ]
    results, visited = [], set()

    def assess(params: InstanceSelection) -> None:
        if params in visited:
            return
        visited.add(params)
        metrics = _score_cache(
            experiment,
            caches[params.use_refiner],
            experiment.calibration_files,
            params,
        )
        results.append({**asdict(params), **summarize_metrics(metrics)})

    for params in tqdm(candidates, desc="Calibrate instance PQ"):
        assess(params)

    def best() -> InstanceSelection:
        row = max(results, key=lambda result: result["macro_pq"])
        return InstanceSelection(
            **{key: row[key] for key in asdict(InstanceSelection())}
        )

    if not experiment.config.smoke:
        for field, values in (
            ("min_area", (20, 40, 120, 200)),
            ("nms_iou", (0.3, 0.6, 0.75)),
        ):
            current = best()
            for value in values:
                assess(replace(current, **{field: value}))
    table = pd.DataFrame(results).sort_values(
        "macro_pq", ascending=False, kind="stable"
    )
    table.to_csv(
        experiment.directory / "instance_calibration.csv", index=False
    )
    return best(), table


def evaluate(experiment: InstanceExperiment) -> None:
    """Calibrate, lock settings, then score untouched reporting observations once."""
    fingerprint = checkpoint_fingerprint(experiment)
    caches = _cache_validation(experiment, fingerprint)
    params, table = calibrate_instances(experiment, caches)
    report = _score_cache(
        experiment,
        caches[params.use_refiner],
        experiment.reporting_files,
        params,
    )
    summary = summarize_metrics(report)
    report.to_csv(experiment.directory / "holdout_metrics.csv", index=False)
    report.groupby("filename").mean(numeric_only=True).to_csv(
        experiment.directory / "holdout_per_image.csv"
    )
    metric_intervals(report, experiment.config.seed).to_csv(
        experiment.directory / "metric_intervals.csv", index=False
    )
    (experiment.directory / "instance_postprocessing.json").write_text(
        json.dumps(asdict(params), indent=2)
    )
    (experiment.directory / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "checkpoint_fingerprint": fingerprint,
                "postprocessing_version": INSTANCE_POSTPROCESSING_VERSION,
                "settings": asdict(params),
                "reporting": summary,
                "calibration_best_pq": float(table.iloc[0].macro_pq),
                "calibration_images": experiment.calibration_files,
                "reporting_images": experiment.reporting_files,
                "smoke_only": experiment.config.smoke,
            },
            indent=2,
        )
    )
    logger.info(
        "{} reporting PQ: {}",
        "SMOKE ONLY" if experiment.config.smoke else "Untouched",
        summary,
    )


def submit(experiment: InstanceExperiment) -> Path:
    """Export test images using locked thresholds and their exact selected checkpoints."""
    manifest = json.loads(
        (experiment.directory / "evaluation_manifest.json").read_text()
    )
    if manifest["checkpoint_fingerprint"] != checkpoint_fingerprint(
        experiment
    ):
        raise ValueError(
            "Checkpoints changed after calibration; run evaluate again"
        )
    if (
        manifest.get("postprocessing_version")
        != INSTANCE_POSTPROCESSING_VERSION
    ):
        raise ValueError(
            "Instance postprocessing changed after calibration; run evaluate again"
        )
    params = InstanceSelection(**manifest["settings"])
    config, runtime = experiment.config, experiment.runtime
    detector = load_instance_model(
        experiment.checkpoints / "detector/best.pt",
        "detector",
        config,
        runtime,
    )
    refiner = (
        load_instance_model(
            experiment.checkpoints / "refiner/best.pt",
            "refiner",
            config,
            runtime,
        )
        if params.use_refiner
        else None
    )
    base = config.base_config()

    def predictions():
        for path in tqdm(
            experiment.test_paths, desc="Predict competition instances"
        ):
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise FileNotFoundError(path)
            with runtime.autocast_context():
                candidates = predict_instances(
                    detector,
                    raw,
                    runtime.device,
                    config.image_size,
                    preprocessing_config=base,
                )
                if refiner is not None:
                    candidates = refine_instances(
                        refiner,
                        raw,
                        candidates,
                        runtime.device,
                        config.crop_size,
                        preprocessing_config=base,
                    )
            yield (
                path.name,
                raw.shape,
                candidate_rles(candidates, raw.shape, params),
            )

    output = experiment.directory / (
        "smoke_instances_DO_NOT_SUBMIT.csv"
        if config.smoke
        else "submission_instances.csv"
    )
    started = time.perf_counter()
    audit = export_instances(predictions(), output, allow_empty=config.smoke)
    (output.with_suffix(".manifest.json")).write_text(
        json.dumps(
            {
                "checkpoint_fingerprint": manifest["checkpoint_fingerprint"],
                "postprocessing_version": INSTANCE_POSTPROCESSING_VERSION,
                "postprocessing": asdict(params),
                "held_out_metrics": manifest["reporting"],
                "test_images": len(audit),
                "detections": int(audit.predicted_instances.sum()),
                "seconds": time.perf_counter() - started,
                "csv_sha256": file_sha256(output),
                "smoke_only": config.smoke,
            },
            indent=2,
        )
    )
    detector = refiner = None
    gc.collect()
    runtime.release_device_cache()
    logger.info("Instance submission: {}", output)
    return output


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, path_type=Path),
    envvar="SOLAR_DATA_ROOT",
)
@click.option(
    "--device", type=click.Choice(["cpu", "cuda", "mps"]), default=None
)
@click.option("--fold", type=click.IntRange(min=0), default=None)
@click.option("--image-size", type=click.IntRange(min=64), default=None)
@click.option("--batch-size", type=click.IntRange(min=1), default=None)
@click.option("--workers", type=click.IntRange(min=0), default=None)
@click.option("--detector-epochs", type=click.IntRange(min=1), default=None)
@click.option("--refiner-epochs", type=click.IntRange(min=0), default=None)
@click.option(
    "--augmentation", type=click.Choice(AUGMENTATION_RECIPES), default=None
)
@click.option(
    "--smoke",
    is_flag=True,
    help="Tiny wiring check; never a performance estimate.",
)
@click.argument(
    "stage",
    type=click.Choice(["run", "train", "evaluate", "submit"]),
    default="run",
)
def main(
    config_path: Path | None,
    data_root: Path | None,
    device: str | None,
    fold: int | None,
    image_size: int | None,
    batch_size: int | None,
    workers: int | None,
    detector_epochs: int | None,
    refiner_epochs: int | None,
    augmentation: str | None,
    smoke: bool,
    stage: str,
) -> None:
    """Train a grayscale Mask R-CNN and validate optional per-instance refinement."""
    try:
        values = json.loads(config_path.read_text()) if config_path else {}
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        if smoke:
            values.update(
                smoke=True,
                pretrained=False,
                detector_epochs=1,
                refiner_epochs=1,
                image_size=128,
                max_detections=10,
                crop_size=64,
                refiner_samples=4,
                selection_images=1,
                batch_size=1,
                refiner_batch_size=2,
                workers=0,
                val_every=1,
            )
        for key, value in {
            "data_root": str(data_root) if data_root else None,
            "fold": fold,
            "image_size": image_size,
            "batch_size": batch_size,
            "workers": workers,
            "detector_epochs": detector_epochs,
            "refiner_epochs": refiner_epochs,
            "augmentation": augmentation,
        }.items():
            if value is not None:
                values[key] = value
        config = InstanceConfig(**values)
        with logging_session(f"instances_{stage}", log_dir=Path("logs")):
            experiment = prepare_instance_experiment(config, device)
            if stage in {"run", "train"}:
                train(experiment)
            if stage in {"run", "evaluate"}:
                evaluate(experiment)
            if stage in {"run", "submit"}:
                submit(experiment)
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()

"""Equal-weight probability ensembles calibrated using held-out predictions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from .data import fold_records
from .evaluation import calibrate
from .models.registry import model_name
from .postprocessing import PostprocessConfig
from .submission import write_submission
from .utils import file_sha256
from .viz import plot_evaluation


@dataclass
class EnsembleResult:
    """Reporting paths for a calibrated combination of independent models."""

    config: object
    run_dir: Path
    diagram_dir: Path
    name: str = "ensemble"


def average_probability_caches(members, directory):
    """Average corresponding maps one image at a time with atomic completion."""
    if len(members) < 2:
        raise ValueError("A cross-model ensemble needs at least two members")
    filenames = set(members[0])
    if not filenames or any(set(member) != filenames for member in members):
        raise ValueError(
            "Ensemble members must cover the same nonempty image set"
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for filename in sorted(filenames):
        destination = directory / f"{Path(filename).stem}.npy"
        result[filename] = destination
        if destination.exists():
            continue
        average = None
        for member in members:
            source = Path(member[filename])
            probabilities = np.load(source, allow_pickle=False).astype(
                np.float32
            )
            if (
                probabilities.ndim != 3
                or probabilities.shape[0] != 3
                or not np.isfinite(probabilities).all()
            ):
                raise ValueError(f"Invalid ensemble probability map: {source}")
            if np.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError(f"Ensemble map is outside [0, 1]: {source}")
            if average is None:
                average = np.zeros_like(probabilities)
            if average.shape != probabilities.shape:
                raise ValueError(
                    "Ensemble members have different image geometry"
                )
            average += probabilities / len(members)
        temporary = destination.with_suffix(".partial.npy")
        with temporary.open("wb") as stream:
            np.save(stream, average.astype(np.float16))
        temporary.replace(destination)
    return result


def run_ensemble(experiments, config, stage):
    """Reuse fold-safe member maps for calibration and an additional submission."""
    first = experiments[0]
    signature = asdict(config) | {"annotation_sha256": first.annotation_hash}
    for key in (
        "output_root",
        "diagram_root",
        "checkpoint_root",
        "data_root",
        "resume",
        "run_training",
        "run_submission",
    ):
        signature.pop(key)
    digest = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()[:10]
    name = f"ensemble_{config.profile}_{digest}"
    result = EnsembleResult(
        config,
        Path(config.output_root) / name,
        Path(config.diagram_root) / name,
    )
    result.run_dir.mkdir(parents=True, exist_ok=True)
    (result.run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2)
    )
    fingerprints = [e.fingerprint() for e in experiments]
    fingerprint = hashlib.sha256("".join(fingerprints).encode()).hexdigest()[
        :12
    ]
    member_names = [model_name(e.config) for e in experiments]
    manifest_path = result.run_dir / "evaluation_manifest.json"
    if stage in {"run", "evaluate"}:
        files = set()
        for fold in config.folds:
            _, validation = fold_records(first.records, fold, config)
            files.update(validation.filename.unique())
        members = [
            {
                filename: e.run_dir
                / f"oof_{fp}"
                / f"{Path(filename).stem}.npy"
                for filename in files
            }
            for e, fp in zip(experiments, fingerprints, strict=True)
        ]
        oof = average_probability_caches(
            members, result.run_dir / f"oof_{fingerprint}"
        )
        params, summary, metrics = calibrate(
            first.repository, first.observations, oof, config, result.run_dir
        )
        manifest_path.write_text(
            json.dumps(
                {
                    "model": "ensemble",
                    "members": member_names,
                    "checkpoint_fingerprint": fingerprint,
                    "holdout_summary": summary,
                    "postprocessing": asdict(params),
                    "weighting": "equal model probabilities",
                },
                indent=2,
            )
        )
        plot_evaluation(
            first.repository, metrics, oof, params, result.diagram_dir
        )
    if stage == "submit" or (stage == "run" and config.run_submission):
        if not manifest_path.is_file():
            raise FileNotFoundError("Evaluate this ensemble before submitting")
        calibration = json.loads(manifest_path.read_text())
        if calibration["checkpoint_fingerprint"] != fingerprint:
            raise ValueError(
                "Ensemble checkpoints changed; evaluate again before submitting"
            )
        paths = (
            first.test_paths[: config.max_test_images]
            if config.max_test_images
            else first.test_paths
        )
        members = [
            {p.name: e.run_dir / f"test_{fp}" / f"{p.stem}.npy" for p in paths}
            for e, fp in zip(experiments, fingerprints, strict=True)
        ]
        test_maps = average_probability_caches(
            members, result.run_dir / f"test_{fingerprint}"
        )
        filename = (
            "smoke_submission_ensemble_DO_NOT_SUBMIT.csv"
            if config.profile == "smoke"
            else "submission_ensemble.csv"
        )
        output = result.run_dir / filename
        audit = write_submission(
            test_maps,
            PostprocessConfig(**calibration["postprocessing"]),
            output,
            allow_empty=config.profile == "smoke",
        )
        if set(audit.filename) != {p.name for p in paths}:
            raise ValueError(
                "Ensemble submission did not cover every selected image"
            )
        (result.run_dir / f"{output.stem}_manifest.json").write_text(
            json.dumps(
                {
                    **calibration,
                    "profile": config.profile,
                    "csv_sha256": file_sha256(output),
                    "test_images": len(audit),
                    "submission_rows": int(audit.predicted_instances.sum()),
                    "member_runs": [str(e.run_dir) for e in experiments],
                    "annotation_sha256": first.annotation_hash,
                },
                indent=2,
            )
        )
        logger.info("Ensemble CSV: {}", output)
    return result

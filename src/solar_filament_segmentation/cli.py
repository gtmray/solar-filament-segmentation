"""Click commands for reproducible filament segmentation experiments."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import click

from .config import Config
from .logging_config import logging_session
from .models.registry import COMPETITION_MODELS, MODEL_REGISTRY


@click.group()
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON configuration; explicit CLI flags take precedence.",
)
@click.option(
    "--profile",
    type=click.Choice(["competition", "balanced", "smoke"]),
    default=None,
    help="Compute preset (default: competition).",
)
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, path_type=Path),
    envvar="SOLAR_DATA_ROOT",
    help="Extracted MAGFiLO dataset root.",
)
@click.option(
    "--output-root",
    type=click.Path(file_okay=False, path_type=Path),
    envvar="SOLAR_OUTPUT_ROOT",
    help="Reports and caches (default: artifacts).",
)
@click.option(
    "--checkpoint-root",
    type=click.Path(file_okay=False, path_type=Path),
    help="Checkpoint directory (default: checkpoints).",
)
@click.option(
    "--diagram-root",
    type=click.Path(file_okay=False, path_type=Path),
    help="Figure directory (default: diagrams).",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default=None,
    help="Default: CUDA, then MPS, then CPU.",
)
@click.option("--epochs", type=click.IntRange(min=1), default=None)
@click.option("--batch-size", type=click.IntRange(min=1), default=None)
@click.option("--workers", type=click.IntRange(min=0), default=None)
@click.option(
    "--models",
    "model_names",
    multiple=True,
    help="Repeat or comma-separate model names; see the models command.",
)
@click.option(
    "--ensemble/--no-ensemble",
    default=None,
    help="Also calibrate/export an equal-weight ensemble of selected models.",
)
@click.option(
    "--model-set",
    type=click.Choice(["competition", "all"]),
    default=None,
    help="Select the diverse competition shortlist or every preset.",
)
@click.option(
    "--folds",
    default=None,
    help="Comma-separated fold IDs; evaluation needs 0 plus another fold.",
)
@click.option("--tile-size", type=click.IntRange(min=32), default=None)
@click.option("--overlap", type=click.IntRange(min=0), default=None)
@click.option("--steps-per-epoch", type=click.IntRange(min=1), default=None)
@click.option(
    "--loss",
    type=click.Choice(["structural", "dice_bce", "focal_tversky"]),
    default=None,
)
@click.option(
    "--detector-model",
    default=None,
    help="YOLO initial checkpoint or YAML (default: yolo26s.pt).",
)
@click.option("--detector-epochs", type=click.IntRange(min=1), default=None)
@click.option(
    "--pretrained/--no-pretrained",
    default=None,
    help="Download/use pretrained encoder and detector weights.",
)
@click.option(
    "--resume/--no-resume",
    default=None,
    help="Resume from last completed epoch (default: resume).",
)
@click.option(
    "--log-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("logs"),
    show_default=True,
)
@click.pass_context
def cli(
    ctx,
    config_path,
    profile,
    data_root,
    output_root,
    checkpoint_root,
    diagram_root,
    device,
    epochs,
    batch_size,
    workers,
    model_names,
    ensemble,
    model_set,
    folds,
    tile_size,
    overlap,
    steps_per_epoch,
    loss,
    detector_model,
    detector_epochs,
    pretrained,
    resume,
    log_dir,
):
    """Train, evaluate, and export solar filament instance segmentation.

    Place shared options before the command. Additional settings can be supplied
    using --config with a JSON object containing Config field names.
    """
    values = {}
    try:
        if config_path:
            values = json.loads(config_path.read_text())
            if not isinstance(values, dict):
                raise ValueError("Configuration must be a JSON object")
            unknown = set(values) - {f.name for f in fields(Config)}
            if unknown:
                raise ValueError(
                    f"Unknown configuration fields: {sorted(unknown)}"
                )
        selected_profile = profile or values.pop("profile", "competition")
        values.pop("profile", None)
        for name, value in {
            "data_root": data_root,
            "output_root": output_root,
            "checkpoint_root": checkpoint_root,
            "diagram_root": diagram_root,
            "epochs": epochs,
            "batch_size": batch_size,
            "workers": workers,
            "pretrained": pretrained,
            "resume": resume,
            "tile_size": tile_size,
            "overlap": overlap,
            "steps_per_epoch": steps_per_epoch,
            "loss": loss,
            "detector_model": detector_model,
            "detector_epochs": detector_epochs,
            "ensemble": ensemble,
        }.items():
            if value is not None:
                values[name] = str(value) if isinstance(value, Path) else value
        if folds is not None:
            values["folds"] = tuple(int(f.strip()) for f in folds.split(","))
        if model_names and model_set:
            raise ValueError("Choose --models or --model-set, not both")
        if model_set:
            values["models"] = (
                COMPETITION_MODELS
                if model_set == "competition"
                else tuple(MODEL_REGISTRY)
            )
        if model_names:
            values["models"] = tuple(
                name.strip()
                for group in model_names
                for name in group.split(",")
                if name.strip()
            )
            if not values["models"]:
                raise ValueError("--models needs at least one model name")
        config = Config.from_profile(selected_profile, **values)
    except (OSError, ValueError, TypeError) as error:
        raise click.ClickException(str(error)) from error
    ctx.obj = {"config": config, "device": device, "log_dir": log_dir}


def _execute(options, stage):
    """Execute one stage inside the project's managed Loguru session."""
    # Defer scientific imports so --help works without loading torch or data.
    from . import pipeline

    try:
        with logging_session(stage, log_dir=options["log_dir"]):
            pipeline.execute_stage(options["config"], options["device"], stage)
    except (OSError, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error


@cli.command()
@click.pass_obj
def run(options):
    """Train, calibrate on OOF predictions, and export a test submission."""
    _execute(options, "run")


@cli.command()
@click.pass_obj
def train(options):
    """Train all configured folds and encoders, saving best/last checkpoints."""
    _execute(options, "train")


@cli.command()
@click.pass_obj
def evaluate(options):
    """Calibrate postprocessing and report held-out PQ from saved checkpoints."""
    _execute(options, "evaluate")


@cli.command()
@click.pass_obj
def submit(options):
    """Export test predictions using existing checkpoints and calibration."""
    _execute(options, "submit")


@cli.command("models")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print machine-readable model specifications.",
)
def list_models(as_json):
    """List presets; arbitrary SMP architecture/encoder pairs are also supported."""
    from dataclasses import asdict

    if as_json:
        click.echo(
            json.dumps(
                [asdict(spec) for spec in MODEL_REGISTRY.values()], indent=2
            )
        )
        return
    for name, spec in MODEL_REGISTRY.items():
        marker = " *" if name in COMPETITION_MODELS else ""
        click.echo(f"{name}{marker}\n  {spec.description}")
    click.echo(
        "\n* Competition shortlist (validate locally before selecting a winner)."
    )
    click.echo("Custom: smp:ARCHITECTURE:ENCODER or yolo:ARCHITECTURE:ENCODER")


if __name__ == "__main__":
    cli()

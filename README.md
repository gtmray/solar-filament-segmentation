# Solar Filament Instance Segmentation

## Problem Statement

Solar filament eruptions are associated with coronal mass ejections that can
disrupt satellites, communications, and power grids. This project aims to trace
each thin, faint filament with its own pixel-level mask in full-disk Hα images
from MAGFiLO. We evaluate the masks using Panoptic Quality (PQ).

## Run the instance segmentation pipeline

Run these commands from the repository root with `uv` installed. The project
uses Python 3.13. The `run` command trains the detector and optional refiner,
evaluates the selected model, and exports a Kaggle submission CSV.

### 0. Update the configuration

Edit [configs/instances_v100.json](configs/instances_v100.json) for your run.
Both launch methods below use this file.

- Set `n_folds` and `fold` to choose the validation split. The supplied config
  uses five folds and holds out fold `0`.
- Set `image_size`, `batch_size`, `refiner_batch_size`, `accumulation`, and
  `workers` for the resources available.
- Set `detector_epochs` and `refiner_epochs` to control the training budgets.
  Set `refiner_epochs` to `0` for a detector-only run.

Point the launcher at the extracted `MAGFiLO_1.0_Kaggle_2026` directory. It must
contain `train/train_images/`, `train/MAGFiLO_1.0_Annotations_kaggle2026_train.json`,
and `test/test_images/`.

### 1. Run directly with `uv`

On a machine with a CUDA GPU, install the locked dependencies and run the
full pipeline. Adjust `--data-root` if the dataset lives elsewhere.

```sh
uv sync --locked
uv run --locked python -m solar_filament_segmentation.instance_pipeline \
  --config configs/instances_v100.json \
  --data-root MAGFiLO_1.0_Kaggle_2026 \
  --device cuda run
```

For a quick CPU check of the training, evaluation, and export steps, use
the smoke run. Its CSV is named `smoke_instances_DO_NOT_SUBMIT.csv`.

```sh
uv run --locked python -m solar_filament_segmentation.instance_pipeline \
  --data-root MAGFiLO_1.0_Kaggle_2026 \
  --device cpu --smoke run
```

### 2. Run with Slurm

On the cluster, check that the partition and GPU request in
[scripts/train.slurm](scripts/train.slurm) match your allocation. From the
repository root, install the dependencies, create the log directory, and
submit the job with the dataset path visible to the compute node.

```sh
uv sync --locked
mkdir -p slurm_output
SOLAR_DATA_ROOT="/path/to/MAGFiLO_1.0_Kaggle_2026" sbatch scripts/train.slurm
```

Use `squeue -u "$USER"` to check job status. For job `12345`, follow
the output with `tail -f slurm_output/slurm-12345.out`, replacing `12345`
with the ID printed by `sbatch`.

### Outputs

With the default output directories, each full run writes evaluation metrics
and `submission_instances.csv` to `artifacts/instances_competition_<run-id>/`.
Model weights are saved in `checkpoints/instances_competition_<run-id>/`.
With `resume` enabled, rerun the same command and configuration to continue
from saved checkpoints.


## Citation

If you use this repository, please cite it as:

```bibtex
@misc{gautam_solar_filament_segmentation,
author = {Gautam, Rewan and Godar, Shiva Ram and Bhattarai, Sukirti},
title = {Tracing the Sun's Faint Threads Through Solar Filament Instance Segmentation},
howpublished = {GitHub repository},
url = {https://github.com/gtmray/solar-filament-segmentation}
}
```

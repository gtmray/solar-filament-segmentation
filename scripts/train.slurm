#!/bin/bash

#SBATCH --job-name=solar_filament_segmentation

#SBATCH --partition=qGPU24

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

#SBATCH --gres=gpu:V100:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00

#SBATCH --output=slurm_output/%j/output.out
#SBATCH --error=slurm_output/%j/output.out

set -euo pipefail

echo "========================================"
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $(hostname)"
echo "Started: $(date)"
echo "========================================"

# Go to the repository directory from which sbatch was executed
cd "$SLURM_SUBMIT_DIR"

echo "Working directory:"
pwd

echo "GPU:"
nvidia-smi

# Run training
uv run solar-filament models

echo "========================================"
echo "Finished: $(date)"
echo "========================================"

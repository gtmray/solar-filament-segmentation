#!/bin/bash

#SBATCH --job-name=solar_filament_segmentation

#SBATCH --partition=qGPU24

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

#SBATCH --gres=gpu:V100:1
#SBATCH --mem=64G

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

# Exercise CUDA and cuDNN on the allocated GPU before preparing the dataset.
uv run --locked --extra detection python - <<'PY'
import torch

print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}", flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable in this GPU allocation")
print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
print(f"Compiled architectures: {torch.cuda.get_arch_list()}", flush=True)
print(f"cuDNN: {torch.backends.cudnn.version()}", flush=True)
layer = torch.nn.Conv2d(1, 4, 3, padding=1).cuda()
layer(torch.randn(2, 1, 32, 32, device="cuda")).square().mean().backward()
torch.cuda.synchronize()
print("CUDA convolution forward/backward passed", flush=True)
PY

# Run U-Net++ with an EfficientNet-B4 encoder.
# Shared CLI options must precede the subcommand (run).
uv run --extra detection solar-filament \
  --config configs/v100.json \
  --data-root "filament-data/MAGFiLO_1.0_Kaggle_2026" \
  --models unetpp-efficientnet-b4 --device cuda run
# uv run --extra detection solar-filament \
#   --data-root "filament-data/MAGFiLO_1.0_Kaggle_2026" \
#   --models unetpp-efficientnet-b4 --folds 0,1 --epochs 12 \
#   --detector-epochs 12 run

echo "========================================"
echo "Finished: $(date)"
echo "========================================"

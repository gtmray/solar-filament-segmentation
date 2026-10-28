"""Device, random seed, precision, and narrowly scoped CUDA recovery."""

from __future__ import annotations

import os
import random
from contextlib import nullcontext

import numpy as np
import torch
from loguru import logger


def select_device():
    """Select the first available backend in CUDA, MPS, CPU order.

    Returns
    -------
    torch.device
        Preferred available device for both training and inference.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Runtime:
    """Own device selection and CUDA fallback state for one experiment.

    Parameters
    ----------
    config : Config
        Precision and CUDA backend settings.
    device : torch.device or str, optional
        Explicit device; otherwise prefer CUDA, MPS, then CPU.
    """

    def __init__(self, config, device=None):
        self.device = (
            torch.device(device) if device is not None else select_device()
        )
        self.state = {}
        self.apply_cuda_runtime(
            {
                "amp_enabled": config.cuda_amp,
                "cudnn_enabled": config.cudnn_enabled,
                "cudnn_benchmark": config.cudnn_benchmark,
            }
        )
        if config.profile == "smoke":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

    def apply_cuda_runtime(self, state):
        """Apply backend settings together so AMP and checkpoint resume stay aligned."""
        self.state.update(state)
        if self.device.type == "cuda":
            torch.backends.cudnn.enabled = self.state["cudnn_enabled"]
            torch.backends.cudnn.benchmark = self.state["cudnn_benchmark"]

    def enable_cuda_engine_fallback(self, error, config):
        """Handle only cuDNN engine-selection failures; propagate other errors."""
        message = str(error).lower()
        engine_failure = any(
            text in message
            for text in (
                "find was unable to find an engine",
                "get was unable to find an engine",
                "unable to find a valid cudnn algorithm",
                "no valid convolution algorithms available in cudnn",
            )
        )
        if (
            self.device.type != "cuda"
            or not getattr(config, "cuda_engine_fallback", True)
            or not engine_failure
            or not (self.state["cudnn_enabled"] or self.state["amp_enabled"])
        ):
            return False
        self.apply_cuda_runtime(
            {
                "amp_enabled": False,
                "cudnn_enabled": False,
                "cudnn_benchmark": False,
            }
        )
        logger.info(
            "CUDA convolution engine selection failed. Retrying on CUDA in float32 "
            "with cuDNN disabled; this can be slower. Training restarts from the last "
            "saved epoch when resume is enabled."
        )
        return True

    def release_device_cache(self):
        """Release unused allocations on the selected accelerator, if any."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def seed_everything(self, seed):
        """Seed Python, NumPy, and PyTorch random number generators."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if self.device.type == "mps":
            torch.mps.manual_seed(seed)

    def autocast_context(self):
        """Use CUDA AMP when enabled; use float32 after a CUDA engine fallback."""
        if self.device.type != "cuda" or not self.state["amp_enabled"]:
            return nullcontext()
        dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        return torch.autocast(device_type="cuda", dtype=dtype)

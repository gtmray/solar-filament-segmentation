"""Atomic checkpoint writes, state snapshots, and content fingerprints."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import torch


def cpu_state(model):
    """Copy model state to independent CPU tensors.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose state should be detached and copied.

    Returns
    -------
    dict
        Independent CPU tensors suitable for checkpoint storage.
    """
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def rng_state(runtime):
    """Capture random states for an exact epoch resume.

    Parameters
    ----------
    runtime : Runtime
        Selected device, including MPS when active.

    Returns
    -------
    dict
        Python, NumPy, PyTorch, and accelerator random states.
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "mps": (
            torch.mps.get_rng_state() if runtime.device.type == "mps" else None
        ),
    }


def restore_rng(state, runtime):
    """Restore Python, NumPy, and device random states.

    Parameters
    ----------
    state : dict
        Random states produced by rng_state.
    runtime : Runtime
        Selected accelerator runtime.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    if runtime.device.type == "mps" and state.get("mps") is not None:
        torch.mps.set_rng_state(state["mps"].cpu())


def atomic_torch_save(payload, path):
    """Write a checkpoint with an atomic file replacement.

    Parameters
    ----------
    payload : dict
        Trusted checkpoint state to serialize.
    path : pathlib.Path
        Destination, replaced only after writing the temporary file.
    """
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(path)


def file_sha256(path):
    """Hash file contents without loading the entire file into memory.

    Parameters
    ----------
    path : str or pathlib.Path
        File to hash in bounded-memory chunks.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

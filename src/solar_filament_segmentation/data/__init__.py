"""Dataset access, preprocessing, sampling, and leakage-aware splits."""

from .dataset import FilamentPatchDataset
from .preprocessing import instance_targets, normalize_gray
from .repository import FilamentRepository, audit_dataset
from .splitting import assign_folds, fold_records

__all__ = [
    "FilamentPatchDataset",
    "FilamentRepository",
    "assign_folds",
    "audit_dataset",
    "fold_records",
    "instance_targets",
    "normalize_gray",
]

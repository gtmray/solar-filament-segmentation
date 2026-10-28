"""CPU baselines requiring no labeled training data or model weights."""

from .classical import (
    BaselineConfig,
    BlackHatBaseline,
    KMeansBaseline,
    LocalContrastBaseline,
    make_baselines,
)

__all__ = [
    "BaselineConfig",
    "BlackHatBaseline",
    "KMeansBaseline",
    "LocalContrastBaseline",
    "make_baselines",
]

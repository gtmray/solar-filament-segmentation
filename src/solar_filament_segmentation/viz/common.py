"""Headless plotting setup and diagram persistence."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.prop_cycle": matplotlib.cycler(
            color=[
                "#0072B2",
                "#D55E00",
                "#009E73",
                "#CC79A7",
                "#E69F00",
                "#56B4E9",
            ]
        ),
    }
)


def save_figure(figure, directory, name):
    """Save and close an explicit figure in the experiment diagram directory.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to persist and close.
    directory : str or pathlib.Path
        Experiment diagram directory, created if needed.
    name : str
        Output filename stem, without the PNG extension.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            directory / f"{name}.{extension}", dpi=300, bbox_inches="tight"
        )
    plt.close(figure)
    logger.info("Diagram: {}", path)

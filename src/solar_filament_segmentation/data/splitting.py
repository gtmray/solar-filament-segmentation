"""Fixed yearly train/validation windows with excluded buffer days."""

from __future__ import annotations

import pandas as pd

from ..config import Config
from ..date_windows import yearly_windows


def assign_folds(
    records: pd.DataFrame, observations: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign the same inclusive month-day windows in every observed year.

    Parameters
    ----------
    records : pandas.DataFrame
        One row per independent annotator set.
    observations : pandas.DataFrame
        One row per physical image with a timestamp.
    config : Config
        Inclusive yearly training and validation boundaries.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame
        Annotator and observation tables with shared ``split`` and ``fold``
        columns. Validation uses fold 0, training -1, and buffer days -2.
        Negative folds are never validation folds.
    """
    train_days, val_days = yearly_windows(
        config.yearly_train_start,
        config.yearly_train_end,
        config.yearly_val_start,
        config.yearly_val_end,
    )
    observations = observations.copy()
    if observations.timestamp.isna().any():
        raise ValueError("Observations must have valid timestamps")
    observations["month_group"] = observations.timestamp.dt.strftime("%Y-%m")
    days = observations.timestamp.dt.strftime("%m-%d")
    observations["split"] = "buffer"
    observations.loc[days.isin(train_days), "split"] = "train"
    observations.loc[days.isin(val_days), "split"] = "val"
    observations["fold"] = observations["split"].map(
        {"train": -1, "val": 0, "buffer": -2}
    )
    records = records.drop(columns=["fold", "split"], errors="ignore").merge(
        observations[["filename", "fold", "split"]],
        on="filename",
        how="left",
        validate="many_to_one",
    )
    if records["split"].isna().any():
        raise ValueError("Every annotator record must have an observation")
    return records, observations


def fold_records(
    records: pd.DataFrame, fold: int, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the fixed yearly split, excluding all buffer observations.

    Parameters
    ----------
    records : pandas.DataFrame
        Annotator records returned by ``assign_folds``.
    fold : int
        Must be zero; retained for checkpoint and pipeline compatibility.
    config : Config
        Optional smoke subset settings. Calendar windows provide the buffer;
        no additional observation-dependent temporal embargo is applied.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame
        Training and validation records with reset indices.
    """
    if fold != 0:
        raise ValueError("Yearly splitting has only fold 0")
    train = records.loc[records["split"] == "train"].copy()
    val = records.loc[records["split"] == "val"].copy()
    if train.empty or val.empty:
        raise ValueError(
            "Yearly windows leave no training or validation observations"
        )
    if not set(train.filename).isdisjoint(val.filename):
        raise ValueError("Training and validation observations overlap")
    if config.profile == "smoke":
        train = train[train.filename.isin(sorted(train.filename.unique())[:4])]
        val = val[val.filename.isin(sorted(val.filename.unique())[:1])]
    return train.reset_index(drop=True), val.reset_index(drop=True)

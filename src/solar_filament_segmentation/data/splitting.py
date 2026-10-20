"""Month-grouped folds and temporal train/validation embargoes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(records, observations, config):
    """Assign month-grouped, abundance-stratified folds without annotator leakage.

    Parameters
    ----------
    records : pandas.DataFrame
        One row per independent annotator set.
    observations : pandas.DataFrame
        One row per physical image with timestamp and mean instance count.
    config : Config
        Number of folds and random seed.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame
        Annotator and observation tables with a shared fold column.
    """
    observations = observations.copy()
    observations["month_group"] = observations.timestamp.dt.strftime("%Y-%m")
    # Strata balance approximate filament abundance, not filament class labels.
    strata = pd.cut(
        observations.n_instances, [-1, 3, 7, 12, np.inf], labels=False
    )
    splitter = StratifiedGroupKFold(
        n_splits=config.n_folds, shuffle=True, random_state=config.seed
    )
    observations["fold"] = -1
    for fold, (_, val_indices) in enumerate(
        splitter.split(observations, strata, observations.month_group)
    ):
        observations.loc[val_indices, "fold"] = fold
    records = records.merge(
        observations[["filename", "fold"]],
        on="filename",
        validate="many_to_one",
    )
    if not (records.groupby("filename").fold.nunique().max() == 1):
        raise ValueError(
            "Annotator sets for one observation were assigned different folds"
        )
    if not (observations.groupby("month_group").fold.nunique().max() == 1):
        raise ValueError(
            "Observations from one month were assigned different folds"
        )
    return records, observations


def fold_records(records, fold, config):
    """Return train/validation annotator records after a temporal embargo.

    Parameters
    ----------
    records : pandas.DataFrame
        Annotator records with fold assignments.
    fold : int
        Held-out fold index.
    config : Config
        Temporal embargo and optional smoke subset settings.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame
        Training and validation records with reset indices.
    """
    val = records[records.fold == fold].copy()
    train = records[records.fold != fold].copy()
    if train.empty or val.empty:
        raise ValueError("Fold has no training or validation observations")
    train_days = train.timestamp.to_numpy(dtype="datetime64[s]")
    val_days = val.timestamp.drop_duplicates().to_numpy(dtype="datetime64[s]")
    distance = np.abs(train_days[:, None] - val_days[None, :]).min(axis=1)
    train = train.loc[
        distance > np.timedelta64(config.embargo_days, "D")
    ].copy()
    if not (set(train.filename).isdisjoint(val.filename)):
        raise ValueError("Training and validation observations overlap")
    if not (len(train) > 0 and len(val) > 0):
        raise ValueError(
            "Temporal embargo left an empty training or validation set"
        )
    if config.profile == "smoke":
        train = train[train.filename.isin(sorted(train.filename.unique())[:4])]
        val = val[val.filename.isin(sorted(val.filename.unique())[:1])]
    return train.reset_index(drop=True), val.reset_index(drop=True)

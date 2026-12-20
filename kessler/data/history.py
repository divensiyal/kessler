"""Rolling archive of every element set we have seen for every object.

Public TLEs carry no uncertainty, but consecutive TLEs of the same object
tell us how wrong the older one was: propagate it to the newer one's epoch
and compare. That needs history. The archive is a parquet table kept in a
GitHub Release asset between runs (see pipeline/state.py); each run appends
element sets whose epoch is new and drops anything older than N days.
With Space-Track credentials, the archive can be seeded with the last two
weeks of `gp_history` on the first run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HISTORY_COLUMNS = [
    "NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT", "FETCHED",
]  # fmt: skip


def empty_history() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in HISTORY_COLUMNS})
    df["NORAD_CAT_ID"] = df["NORAD_CAT_ID"].astype("int64")
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
    df["FETCHED"] = pd.to_datetime(df["FETCHED"], utc=True)
    return df


def load_history(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty_history()
    df = pd.read_parquet(path)
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
    df["FETCHED"] = pd.to_datetime(df["FETCHED"], utc=True)
    return df


def save_history(df: pd.DataFrame, path: str | Path) -> None:
    df.to_parquet(path, index=False, compression="zstd")


def append_history(
    history: pd.DataFrame, gp: pd.DataFrame, fetched_at: pd.Timestamp, keep_days: float = 21.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add element sets with an epoch we have not stored yet.

    Returns (new_history, rows_that_were_new).
    """
    new = gp[[c for c in HISTORY_COLUMNS if c != "FETCHED"]].copy()
    new["FETCHED"] = fetched_at
    if len(history):
        key_old = pd.MultiIndex.from_frame(history[["NORAD_CAT_ID", "EPOCH"]])
        key_new = pd.MultiIndex.from_frame(new[["NORAD_CAT_ID", "EPOCH"]])
        new = new[~key_new.isin(key_old)]
    merged = pd.concat([history, new], ignore_index=True) if len(history) else new.reset_index(drop=True)
    cutoff = fetched_at - pd.Timedelta(days=keep_days)
    merged = merged[merged["EPOCH"] >= cutoff]
    merged = merged.sort_values(["NORAD_CAT_ID", "EPOCH"]).reset_index(drop=True)
    return merged, new.reset_index(drop=True)

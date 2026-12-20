"""Time conversions that do not depend on pandas' datetime resolution.

pandas 3 may store datetimes in s/ms/us/ns units, so `.astype("int64")`
does not reliably give nanoseconds. Subtracting the Unix epoch does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def to_unix(values) -> np.ndarray:
    """Seconds since 1970 (float) for a datetime Series/Index/array/scalar."""
    if isinstance(values, pd.Series):
        s = values if values.dt.tz is not None else values.dt.tz_localize("UTC")
        return ((s - _EPOCH) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)
    idx = pd.DatetimeIndex(np.atleast_1d(values))
    idx = idx if idx.tz is not None else idx.tz_localize("UTC")
    return np.asarray((idx - _EPOCH) / pd.Timedelta(seconds=1), dtype=float)

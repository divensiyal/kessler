"""Vectorized SGP4 over a time grid, laid out for screening.

`SatrecArray.sgp4` (the C++ SGP4 from the sgp4 package, which Overhead's
`propagate_batch` also uses) propagates every object to every time in one
call. Screening needs "all objects at one time" to be contiguous in memory,
so results are written time-major: positions[t, object, xyz].

Times are processed in blocks to keep peak memory bounded: a 6-hour chunk
for 30,000 objects at 60 s spacing is 361 x 30,000 x 3 doubles = 260 MB
per array.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from sgp4.api import SatrecArray, jday


def jd_fr(t: datetime) -> tuple[float, float]:
    t = t.astimezone(UTC)
    return jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)


def jd_fr_grid(t0: datetime, n: int, step_s: float) -> tuple[np.ndarray, np.ndarray]:
    jd0, fr0 = jd_fr(t0)
    fr = fr0 + np.arange(n) * (step_s / 86400.0)
    whole = np.floor(fr)
    return jd0 + whole, fr - whole


@dataclass
class Ephemeris:
    t0: datetime  # time of sample 0
    step_s: float
    r: np.ndarray  # (T, N, 3) km, TEME
    v: np.ndarray  # (T, N, 3) km/s, TEME
    valid: np.ndarray  # (N,) bool - False if SGP4 failed anywhere in the window

    @property
    def n_times(self) -> int:
        return self.r.shape[0]

    def time_of(self, k: float) -> datetime:
        return self.t0 + timedelta(seconds=float(k) * self.step_s)


def propagate_grid(sats: SatrecArray, t0: datetime, n_times: int, step_s: float, block: int = 24) -> Ephemeris:
    jd, fr = jd_fr_grid(t0, n_times, step_s)
    n_obj = len(sats)
    r = np.empty((n_times, n_obj, 3))
    v = np.empty((n_times, n_obj, 3))
    bad = np.zeros(n_obj, dtype=bool)
    for k0 in range(0, n_times, block):
        k1 = min(k0 + block, n_times)
        e, rb, vb = sats.sgp4(jd[k0:k1], fr[k0:k1])  # (N, b), (N, b, 3)
        bad |= (e != 0).any(axis=1) | ~np.isfinite(rb).all(axis=(1, 2))
        r[k0:k1] = rb.transpose(1, 0, 2)
        v[k0:k1] = vb.transpose(1, 0, 2)
    if bad.any():
        # Park failed objects far away (each in its own spot) so nothing matches them.
        idx = np.flatnonzero(bad)
        r[:, idx, 0] = 1e8 + 1000.0 * idx
        r[:, idx, 1:] = 0.0
        v[:, idx, :] = 0.0
    return Ephemeris(t0=t0, step_s=step_s, r=r, v=v, valid=~bad)

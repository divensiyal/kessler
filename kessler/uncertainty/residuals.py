"""Pseudo-observations of TLE error from consecutive element sets.

For one object with element sets e_0 ... e_m (epochs t_0 < ... < t_m):
propagate the older set e_a to the epoch of a newer set e_b and compare
with e_b's own position at its epoch (its most accurate point, since an
element set is fitted to radar observations around its epoch). The
difference, expressed in the radial / in-track / cross-track (RTN) frame,
is a sample of "how wrong a TLE is after dt = t_b - t_a days".

All m x m propagations for one object are a single SatrecArray call.
The same residual table feeds three things: the covariance model
(uncertainty/model.py), the ML error-correction model (ml/), and the
manoeuvre detector's per-object baselines (maneuvers/).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from overhead.orbits import OrbitalElements, to_satrec
from sgp4.api import SatrecArray

from ..screening.ephemeris import jd_fr

ELEMENT_COLS = [
    "NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT",
]  # fmt: skip


def rtn_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(E,3,3) rows = unit radial, in-track, cross-track vectors."""
    r = np.atleast_2d(r)
    v = np.atleast_2d(v)
    R = r / np.linalg.norm(r, axis=1, keepdims=True)
    N = np.cross(r, v)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    T = np.cross(N, R)
    return np.stack([R, T, N], axis=1)


def elements_from_row(row: dict) -> OrbitalElements:
    rec = dict(row)
    rec["EPOCH"] = pd.Timestamp(rec["EPOCH"]).to_pydatetime()
    rec.setdefault("OBJECT_NAME", "")
    return OrbitalElements.from_omm(rec)


def compute_residuals(
    history: pd.DataFrame,
    max_dt_days: float = 7.0,
    min_dt_days: float = 0.02,
    max_sets: int = 40,
    max_lag: int = 8,
) -> pd.DataFrame:
    """Residual table: one row per (older set a, newer set b) pair of an object.

    Each newer set is compared with at most `max_lag` preceding sets, which
    keeps the table at O(objects x sets x max_lag) rows.
    """
    parts = []
    hist = history.sort_values(["NORAD_CAT_ID", "EPOCH"]).reset_index(drop=True)
    counts = hist.groupby("NORAD_CAT_ID").size()
    hist = hist[hist["NORAD_CAT_ID"].isin(counts[counts >= 2].index)]
    for norad, g in hist.groupby("NORAD_CAT_ID", sort=False):
        g = g.tail(max_sets)
        epochs = g["EPOCH"].to_numpy()
        m = len(g)
        try:
            sats = SatrecArray([to_satrec(elements_from_row(r)) for r in g[ELEMENT_COLS].to_dict("records")])
        except Exception:
            continue
        jdfr = [jd_fr(pd.Timestamp(t).to_pydatetime()) for t in epochs]
        jd = np.array([x[0] for x in jdfr])
        fr = np.array([x[1] for x in jdfr])
        err, r, v = sats.sgp4(jd, fr)  # r[a, b] = set a propagated to epoch b
        idx = np.arange(m)
        truth_r = r[idx, idx]  # (m,3) each set at its own epoch
        basis = rtn_basis(truth_r, v[idx, idx])  # (m,3,3)
        diff = r - truth_r[None, :, :]  # (a, b, 3)
        d = np.einsum("bij,abj->abi", basis, diff)
        t_days = (epochs - epochs[0]) / np.timedelta64(1, "s") / 86400.0
        dt = t_days[None, :] - t_days[:, None]  # dt[a, b]
        lag = idx[None, :] - idx[:, None]
        ok = (lag >= 1) & (lag <= max_lag) & (dt >= min_dt_days) & (dt <= max_dt_days) & (err == 0)
        ok &= (err[idx, idx] == 0)[None, :]
        a_i, b_i = np.nonzero(ok)
        if len(a_i) == 0:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "NORAD_CAT_ID": norad,
                    "epoch_a": epochs[a_i],
                    "epoch_b": epochs[b_i],
                    "dt_days": dt[a_i, b_i],
                    "dR": d[a_i, b_i, 0],
                    "dT": d[a_i, b_i, 1],
                    "dN": d[a_i, b_i, 2],
                    "row_a": g.index.to_numpy()[a_i],
                }
            )
        )
    if not parts:
        return pd.DataFrame(
            columns=["NORAD_CAT_ID", "epoch_a", "epoch_b", "dt_days", "dR", "dT", "dN", *ELEMENT_COLS[2:]]
        )
    out = pd.concat(parts, ignore_index=True)
    # Attach the older set's elements (the features available at prediction time).
    feats = hist.loc[out["row_a"], ELEMENT_COLS[2:]].reset_index(drop=True)
    out = pd.concat([out.drop(columns="row_a"), feats], axis=1)
    out["epoch_a"] = pd.to_datetime(out["epoch_a"], utc=True)
    out["epoch_b"] = pd.to_datetime(out["epoch_b"], utc=True)
    return out

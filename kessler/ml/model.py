"""Learning the systematic error of TLE-based predictions.

SGP4 + a TLE is a simplified model: its drag is a single fitted number,
it ignores the actual solar activity after the epoch, and its errors have
structure (e.g. the in-track error of a low, draggy object grows in a
predictable direction when the atmosphere is denser than when its TLE was
fitted). A gradient-boosted tree model learns
        (older TLE, propagation time, space weather) -> RTN error
from the residual table (older TLE propagated to a newer TLE's epoch vs
the newer TLE at its epoch, i.e. a later observed position).

Evaluation is out-of-time, following Solarstorm's validation design (time-
ordered split + embargo gap, always against a baseline): training pairs end
before the cut-off minus an embargo, and test pairs start from element sets
published after the cut-off, so the model is scored on TLEs it never saw -
exactly how it is used (predicting the future). It is only switched on when
it beats plain SGP4 on that held-out set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..spaceweather import KpSeries
from ..timeutil import to_unix
from ..uncertainty.model import regime_of, type_group
from ..uncertainty.residuals import rtn_basis

log = logging.getLogger(__name__)

FEATURES = [
    "dt_days", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "BSTAR", "MEAN_MOTION_DOT",
    "perigee_km", "apogee_km", "type_code", "regime_code", "log_rcs", "kp_mean", "kp_max", "sin_u", "cos_u",
]  # fmt: skip
TARGETS = ["dR", "dT", "dN"]
TYPE_CODES = {"PAY": 0, "RB": 1, "DEB": 2}
REGIME_CODES = {"LEO-low": 0, "LEO-mid": 1, "LEO-high": 2, "MEO": 3, "GEO": 4, "HEO": 5}
MU = 398600.4418
RE = 6378.137
EMBARGO = pd.Timedelta(hours=12)


def feature_frame(
    el: pd.DataFrame, dt_days: np.ndarray, t_from: np.ndarray, t_to: np.ndarray, meta: pd.DataFrame, kp: KpSeries
) -> pd.DataFrame:
    """el: element columns of the TLE used for prediction (row-aligned with meta)."""
    n = el["MEAN_MOTION"].to_numpy() * 2 * np.pi / 86400.0
    a = np.cbrt(MU / n**2)
    e = el["ECCENTRICITY"].to_numpy()
    per = a * (1 - e) - RE
    apo = a * (1 + e) - RE
    # Argument of latitude at the target time (where in the orbit the error is evaluated).
    u = np.radians(el["ARG_OF_PERICENTER"].to_numpy() + el["MEAN_ANOMALY"].to_numpy()) + n * dt_days * 86400.0
    X = pd.DataFrame(
        {
            "dt_days": dt_days,
            "MEAN_MOTION": el["MEAN_MOTION"].to_numpy(),
            "ECCENTRICITY": e,
            "INCLINATION": el["INCLINATION"].to_numpy(),
            "BSTAR": el["BSTAR"].to_numpy(),
            "MEAN_MOTION_DOT": el["MEAN_MOTION_DOT"].to_numpy(),
            "perigee_km": per,
            "apogee_km": apo,
            "type_code": [TYPE_CODES[t] for t in type_group(meta["OBJECT_TYPE"].fillna("UNK").to_numpy())],
            "regime_code": [REGIME_CODES[r] for r in regime_of(per, apo, e)],
            "log_rcs": np.log10(pd.to_numeric(meta["RCS"], errors="coerce").fillna(0.05).clip(1e-3, 1e3).to_numpy()),
            "kp_mean": kp.mean_between(t_from, t_to),
            "kp_max": kp.max_between(t_from, t_to),
            "sin_u": np.sin(u),
            "cos_u": np.cos(u),
        }
    )
    return X[FEATURES]


@dataclass
class ErrorModel:
    models: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    active: bool = False

    def save(self, path: str | Path) -> None:
        joblib.dump({"models": self.models, "metrics": self.metrics, "active": self.active}, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> ErrorModel:
        p = Path(path)
        if not p.exists():
            return cls()
        d = joblib.load(p)
        return cls(d["models"], d["metrics"], d["active"])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.stack([self.models[t].predict(X) for t in TARGETS], axis=1)


def _error_stats(err3: np.ndarray, dt: np.ndarray) -> dict:
    norm = np.linalg.norm(err3, axis=1)
    out = {
        "median_km": float(np.median(norm)),
        "rmse_km": float(np.sqrt(np.mean(norm**2))),
        "p90_km": float(np.quantile(norm, 0.9)),
    }
    buckets = [(0, 1), (1, 2), (2, 4), (4, 7.01)]
    out["by_dt"] = [
        {"dt": f"{lo}-{int(hi)} d", "n": int(((dt >= lo) & (dt < hi)).sum()),
         "median_km": float(np.median(norm[(dt >= lo) & (dt < hi)])) if ((dt >= lo) & (dt < hi)).any() else None}
        for lo, hi in buckets
    ]  # fmt: skip
    return out


def train_error_model(
    residuals: pd.DataFrame,
    catalog_df: pd.DataFrame,
    kp: KpSeries,
    min_rows: int = 3000,
    max_rows: int = 600_000,
    test_frac: float = 0.25,
    seed: int = 0,
) -> ErrorModel:
    model = ErrorModel()
    meta = catalog_df.set_index("NORAD_CAT_ID")
    res = residuals[residuals["NORAD_CAT_ID"].isin(meta.index)]
    # Drop pairs that span a manoeuvre: they are not "prediction error".
    res = res[(res[TARGETS].abs().max(axis=1) < 50.0)]
    model.metrics = {"rows_available": int(len(res)), "min_rows": min_rows}
    if len(res) < min_rows:
        model.metrics["status"] = "collecting data"
        return model
    if len(res) > max_rows:
        res = res.sample(max_rows, random_state=seed)
    res = res.sort_values("epoch_b").reset_index(drop=True)
    m = meta.loc[res["NORAD_CAT_ID"]].reset_index()
    ta = to_unix(res["epoch_a"])
    tb = to_unix(res["epoch_b"])
    X = feature_frame(res, res["dt_days"].to_numpy(), ta, tb, m, kp)
    Y = res[TARGETS].to_numpy()
    # Out-of-time split with an embargo (the validation design Solarstorm uses):
    # train pairs end before (cutoff - embargo); test pairs START after the cutoff,
    # so the model is scored on element sets it has never seen - no shared TLEs.
    cut = res["epoch_b"].quantile(1 - test_frac)
    tr = (res["epoch_b"] < cut - EMBARGO).to_numpy()
    te = (res["epoch_a"] >= cut).to_numpy()
    if tr.sum() < min_rows * 0.6 or te.sum() < 200:
        model.metrics["status"] = "collecting data"
        return model
    for k, t in enumerate(TARGETS):
        reg = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=seed,
        )  # fmt: skip
        reg.fit(X[tr], Y[tr, k])
        model.models[t] = reg
    pred = model.predict(X[te])
    dt_te = res["dt_days"].to_numpy()[te]
    before = _error_stats(Y[te], dt_te)
    after = _error_stats(Y[te] - pred, dt_te)
    imp_med = 1 - after["median_km"] / before["median_km"]
    imp_rmse = 1 - after["rmse_km"] / before["rmse_km"]
    per_axis = {
        t: {
            "before_km": float(np.median(np.abs(Y[te, k]))),
            "after_km": float(np.median(np.abs(Y[te, k] - pred[:, k]))),
        }
        for k, t in enumerate(TARGETS)
    }
    importances = _permutation_importance(model, X[te].iloc[:4000], Y[te][:4000])
    model.active = bool(imp_med > 0.03 and imp_rmse > 0)
    model.metrics.update(
        status="active" if model.active else "trained, not better than SGP4 - disabled",
        rows_train=int(tr.sum()), rows_test=int(te.sum()), cutoff=str(cut),
        embargo_hours=EMBARGO.total_seconds() / 3600,
        objects=int(res["NORAD_CAT_ID"].nunique()),
        test_before=before, test_after=after,
        improvement_median=round(float(imp_med), 4), improvement_rmse=round(float(imp_rmse), 4),
        per_axis=per_axis, feature_importance=importances,
    )  # fmt: skip
    return model


def _permutation_importance(model: ErrorModel, X: pd.DataFrame, Y: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    base = np.median(np.linalg.norm(Y - model.predict(X), axis=1))
    out = {}
    for f in FEATURES:
        Xp = X.copy()
        Xp[f] = rng.permutation(Xp[f].to_numpy())
        out[f] = float(np.median(np.linalg.norm(Y - model.predict(Xp), axis=1)) - base)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


class Corrector:
    """Applies a trained ErrorModel to positions at TCA during assessment."""

    def __init__(self, model: ErrorModel, catalog_df: pd.DataFrame, kp: KpSeries):
        self.model = model
        self.df = catalog_df
        self.kp = kp
        self.active = model.active and bool(model.models)

    def correct(self, idx, tca_unix, r, v, dt_days) -> np.ndarray:
        meta = self.df.iloc[idx]
        epoch = to_unix(meta["EPOCH"])
        X = feature_frame(meta, np.asarray(dt_days), epoch, np.asarray(tca_unix), meta, self.kp)
        d_rtn = self.model.predict(X)  # predicted (SGP4 - truth) in RTN
        B = rtn_basis(r, v)
        return r - np.einsum("eki,ek->ei", B, d_rtn)

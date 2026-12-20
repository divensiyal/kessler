"""Position uncertainty of a TLE as a function of propagation time.

Model (per axis x in radial R, in-track T, cross-track N):

    sigma_x(dt)^2 = a_x^2 + (b_x * dt)^2 + (c_x * dt^2)^2      dt in days

  a: error at epoch (the orbit fit itself),
  b: linear growth (wrong period / mean motion),
  c: quadratic growth, dominant in-track for LEO: an unmodelled drag change
     alters the period, and a period error accumulates as a growing
     along-track drift.

Fitting: residuals (uncertainty/residuals.py) are grouped by orbit class
(regime x object type) and binned by dt. A robust RMS per bin
(sqrt(median(d^2)/0.455), immune to manoeuvre outliers) is fitted with
non-negative least squares on [1, dt^2, dt^4] - the model is linear in
(a^2, b^2, c^2). Classes with too little data keep literature-scale
priors. Each object then gets a scale factor per axis (empirical Bayes:
its own normalised residuals, shrunk towards 1 when it has few pairs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

AXES = ("R", "T", "N")
DT_BINS = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0])

# Starting values (km, km/day, km/day^2) - order of magnitude from published
# TLE accuracy studies (~0.1-1 km at epoch, LEO along-track growth of
# ~1-3 km/day). Replaced by fitted values once history accumulates.
PRIORS = {
    "LEO-low": {"R": (0.10, 0.08, 0.02), "T": (0.40, 0.60, 0.50), "N": (0.10, 0.05, 0.0)},
    "LEO-mid": {"R": (0.08, 0.04, 0.006), "T": (0.30, 0.30, 0.15), "N": (0.08, 0.03, 0.0)},
    "LEO-high": {"R": (0.10, 0.03, 0.003), "T": (0.30, 0.20, 0.05), "N": (0.10, 0.03, 0.0)},
    "MEO": {"R": (0.5, 0.1, 0.0), "T": (2.0, 0.5, 0.05), "N": (0.5, 0.1, 0.0)},
    "GEO": {"R": (1.0, 0.3, 0.0), "T": (5.0, 1.5, 0.1), "N": (1.0, 0.3, 0.0)},
    "HEO": {"R": (1.0, 0.5, 0.05), "T": (5.0, 3.0, 0.5), "N": (1.0, 0.3, 0.0)},
}
TYPE_FACTOR = {"PAY": 1.0, "RB": 1.2, "DEB": 1.6}  # debris: higher area-to-mass, larger drag errors


def regime_of(perigee_km: np.ndarray, apogee_km: np.ndarray, ecc: np.ndarray) -> np.ndarray:
    perigee_km = np.asarray(perigee_km)
    apogee_km = np.asarray(apogee_km)
    ecc = np.asarray(ecc)
    out = np.full(perigee_km.shape, "LEO-high", dtype=object)
    out[perigee_km < 900] = "LEO-mid"
    out[perigee_km < 500] = "LEO-low"
    mean_alt = 0.5 * (perigee_km + apogee_km)
    out[(apogee_km >= 2000) & (mean_alt < 30000)] = "MEO"
    out[(mean_alt >= 30000) & (mean_alt < 40000) & (ecc < 0.05)] = "GEO"
    out[(ecc >= 0.25) & (perigee_km >= 0)] = "HEO"
    out[(mean_alt >= 40000)] = "HEO"
    return out


def type_group(object_type: np.ndarray) -> np.ndarray:
    t = np.asarray(object_type, dtype=object)
    out = np.full(t.shape, "DEB", dtype=object)
    out[t == "PAY"] = "PAY"
    out[t == "R/B"] = "RB"
    return out


def class_keys(df: pd.DataFrame) -> np.ndarray:
    reg = regime_of(df["PERIGEE_KM"].to_numpy(), df["APOGEE_KM"].to_numpy(), df["ECCENTRICITY"].to_numpy())
    typ = type_group(df["OBJECT_TYPE"].to_numpy())
    return np.array([f"{r}|{t}" for r, t in zip(reg, typ, strict=True)], dtype=object)


def prior_params(key: str) -> dict[str, tuple[float, float, float]]:
    reg, typ = key.split("|")
    f = TYPE_FACTOR.get(typ, 1.0)
    return {ax: (a, b * f, c * f) for ax, (a, b, c) in PRIORS[reg].items()}


def robust_rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.median(x**2) / 0.4549))


@dataclass
class UncertaintyModel:
    params: dict[str, dict[str, tuple[float, float, float]]] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)  # class -> "fit" | "prior"
    n_pairs: dict[str, int] = field(default_factory=dict)
    object_scale: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    fit_table: list[dict] = field(default_factory=list)  # binned values for the website chart

    def class_params(self, key: str) -> dict[str, tuple[float, float, float]]:
        return self.params.get(key) or prior_params(key)

    def sigma(self, keys: np.ndarray, norad: np.ndarray, dt_days: np.ndarray) -> np.ndarray:
        """(E,3) 1-sigma R, T, N in km."""
        dt = np.abs(np.asarray(dt_days, dtype=float))
        out = np.empty((len(dt), 3))
        uniq = pd.unique(keys)
        for key in uniq:
            sel = keys == key
            p = self.class_params(key)
            for k, ax in enumerate(AXES):
                a, b, c = p[ax]
                out[sel, k] = np.sqrt(a**2 + (b * dt[sel]) ** 2 + (c * dt[sel] ** 2) ** 2)
        if self.object_scale:
            scale = np.array([self.object_scale.get(int(n), (1.0, 1.0, 1.0)) for n in norad])
            out *= scale
        return out

    # ---- fitting ------------------------------------------------------
    @classmethod
    def fit(cls, residuals: pd.DataFrame, catalog_df: pd.DataFrame, min_pairs: int = 40) -> UncertaintyModel:
        model = cls()
        if residuals is None or len(residuals) == 0:
            return model
        meta = catalog_df.set_index("NORAD_CAT_ID")
        res = residuals[residuals["NORAD_CAT_ID"].isin(meta.index)].copy()
        if len(res) == 0:
            return model
        res["key"] = class_keys(meta.loc[res["NORAD_CAT_ID"]].reset_index())
        res["bin"] = np.digitize(res["dt_days"], DT_BINS) - 1
        for key, g in res.groupby("key"):
            model.n_pairs[key] = len(g)
            if len(g) < min_pairs:
                continue
            fitted = {}
            for ax in AXES:
                rows = []
                for _, gb in g.groupby("bin"):
                    if len(gb) >= 8:
                        rows.append((gb["dt_days"].median(), robust_rms(gb["d" + ax].to_numpy()), len(gb)))
                if len(rows) < 2:
                    break
                t = np.array([r[0] for r in rows])
                y = np.array([r[1] for r in rows])
                w = np.sqrt(np.array([r[2] for r in rows], dtype=float))
                A = np.stack([np.ones_like(t), t**2, t**4], axis=1)
                # Relative-error weighting: fit sigma^2 with weights 1/sigma^2.
                coef, _ = nnls(A * (w / y**2)[:, None], y**2 * (w / y**2))
                a2, b2, c2 = coef
                fitted[ax] = (float(np.sqrt(a2)), float(np.sqrt(b2)), float(np.sqrt(c2)))
                model.fit_table += [
                    {"class": key, "axis": ax, "dt_days": float(ti), "rms_km": float(yi), "n": int(ni)}
                    for ti, yi, ni in rows
                ]
            if len(fitted) == 3:
                # Guard against degenerate fits: never below 25% of the prior.
                pri = prior_params(key)
                for ax in AXES:
                    fitted[ax] = tuple(max(f, 0.25 * p) for f, p in zip(fitted[ax], pri[ax], strict=True))
                model.params[key] = fitted
                model.source[key] = "fit"
        # Per-object scale factors (shrunk towards 1 with nu0 pseudo-pairs).
        nu0 = 6.0
        keys = res["key"].to_numpy()
        sig = model.sigma(keys, np.zeros(len(res), dtype=int), res["dt_days"].to_numpy())
        model.object_scale = {}
        z2 = (res[["dR", "dT", "dN"]].to_numpy() / sig) ** 2
        z2 = np.minimum(z2, 25.0)  # cap outliers (manoeuvres) at 5 sigma
        zdf = pd.DataFrame(z2, columns=list(AXES))
        zdf["NORAD_CAT_ID"] = res["NORAD_CAT_ID"].to_numpy()
        agg = zdf.groupby("NORAD_CAT_ID").agg(["sum", "count"])
        for norad, row in agg.iterrows():
            n = row[("R", "count")]
            scales = tuple(float(np.clip(np.sqrt((nu0 + row[(ax, "sum")]) / (nu0 + n)), 0.3, 5.0)) for ax in AXES)
            model.object_scale[int(norad)] = scales
        return model

    # ---- persistence ----------------------------------------------------
    def to_json(self) -> dict:
        return {
            "params": self.params,
            "source": self.source,
            "n_pairs": self.n_pairs,
            "object_scale": {str(k): v for k, v in self.object_scale.items()},
            "fit_table": self.fit_table,
        }

    @classmethod
    def from_json(cls, d: dict) -> UncertaintyModel:
        return cls(
            params={k: {ax: tuple(v) for ax, v in p.items()} for k, p in d.get("params", {}).items()},
            source=d.get("source", {}),
            n_pairs=d.get("n_pairs", {}),
            object_scale={int(k): tuple(v) for k, v in d.get("object_scale", {}).items()},
            fit_table=d.get("fit_table", []),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: str | Path) -> UncertaintyModel:
        p = Path(path)
        return cls.from_json(json.loads(p.read_text())) if p.exists() else cls()

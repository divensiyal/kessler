"""Storm-time widening of in-track uncertainty.

Why storms matter: a geomagnetic storm heats the thermosphere, which
expands, so density at a given altitude rises (often 2-5x at 400-600 km).
A TLE's drag term (B*, mean-motion derivative) was fitted to recent,
quieter conditions, so SGP4 under-predicts the decay: the object's real
orbit shrinks faster, its period gets shorter and it runs ahead of the
prediction along its track. That error grows quadratically with time.

Model:
 1. Exospheric temperature (Jacchia-style): T = 379 + 3.24 F10.7 + 28 Kp + 0.03 e^Kp  [K]
 2. Density scale height H = kT/(m g), m = 16 amu (atomic oxygen dominates
    from ~200 to ~600 km). Relative to the reference temperature:
        rho_storm/rho_ref = exp((h - 120 km) (1/H_ref - 1/H_storm)),  clipped to [1, 6]
 3. Extra drag fraction eps(t) = ratio - 1. The semi-major-axis decay rate
    adot (from the TLE's mean-motion derivative) becomes adot*(1+eps), so the
    extra decay is da(t) = |adot| * integral(eps), and the along-track drift
    it causes is
        dT(t) = (3/2) n * integral(da) = (3/2) n |adot| * double-integral(eps)
 4. dT is added in quadrature to the in-track sigma (forecast timing and
    strength are uncertain, so it is treated as uncertainty, not a bias).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..spaceweather import SpaceWeather

K_OVER_M_O = 1.380649e-23 / (16 * 1.66054e-27)  # J/(kg K) for atomic oxygen
RE = 6378.137
MU = 398600.4418


def exospheric_temperature(f107: float, kp: np.ndarray) -> np.ndarray:
    kp = np.asarray(kp, dtype=float)
    return 379.0 + 3.24 * f107 + 28.0 * kp + 0.03 * np.exp(kp)


def density_ratio(alt_km: np.ndarray, T: np.ndarray, T_ref: float) -> np.ndarray:
    alt = np.asarray(alt_km, dtype=float)
    g = 9.80665 * (RE / (RE + alt)) ** 2
    H_ref = K_OVER_M_O * T_ref / g / 1000.0  # km
    H = K_OVER_M_O * np.asarray(T) / g / 1000.0
    return np.clip(np.exp((alt - 120.0) * (1.0 / H_ref - 1.0 / H)), 1.0, 6.0)


def decay_rate_km_s(mean_motion_rev_day: np.ndarray, ndot_field: np.ndarray) -> np.ndarray:
    """|da/dt| from the TLE mean-motion derivative (the TLE field is ndot/2, rev/day^2)."""
    n = np.asarray(mean_motion_rev_day) * 2 * np.pi / 86400.0
    ndot = 2.0 * np.maximum(np.asarray(ndot_field), 0.0) * 2 * np.pi / 86400.0**2
    a = np.cbrt(MU / n**2)
    return (2.0 / 3.0) * a * ndot / n


class StormWidener:
    """Precomputes eps(t) integrals per object on the 3-hour forecast grid."""

    def __init__(self, sw: SpaceWeather, now, catalog_df: pd.DataFrame):
        self.sw = sw
        self.t_ref = exospheric_temperature(sw.f107, sw.reference_kp(now))
        self.grid = sw.times
        self.t0 = self.grid[0].timestamp()
        T = exospheric_temperature(sw.f107, sw.kp)  # (G,)
        alt = np.clip(catalog_df["PERIGEE_KM"].to_numpy() * 0.7 + catalog_df["APOGEE_KM"].to_numpy() * 0.3, 150, 2000)
        self.eps = density_ratio(alt[:, None], T[None, :], self.t_ref) - 1.0  # (N, G)
        self.eps[alt > 1200] = 0.0  # drag negligible
        dt = 3 * 3600.0
        I1 = np.concatenate([np.zeros((len(alt), 1)), np.cumsum(self.eps * dt, axis=1)], axis=1)  # (N, G+1)
        mid = 0.5 * (I1[:, 1:] + I1[:, :-1])
        I2 = np.concatenate([np.zeros((len(alt), 1)), np.cumsum(mid * dt, axis=1)], axis=1)
        self.I1, self.I2 = I1, I2
        self.coef = (
            1.5
            * (catalog_df["MEAN_MOTION"].to_numpy() * 2 * np.pi / 86400.0)
            * decay_rate_km_s(catalog_df["MEAN_MOTION"].to_numpy(), catalog_df["MEAN_MOTION_DOT"].to_numpy())
        )
        self.max_eps = self.eps.max(axis=1)

    def _interp(self, M: np.ndarray, idx: np.ndarray, t_unix: np.ndarray) -> np.ndarray:
        x = np.clip((t_unix - self.t0) / (3 * 3600.0), 0, M.shape[1] - 1.000001)
        k = np.floor(x).astype(int)
        f = x - k
        return M[idx, k] * (1 - f) + M[idx, k + 1] * f

    def intrack_km(self, idx: np.ndarray, epoch_unix: np.ndarray, tca_unix: np.ndarray) -> np.ndarray:
        """Extra 1-sigma in-track error (km) for objects `idx` at TCA."""
        e = np.minimum(epoch_unix, tca_unix)
        I1e = self._interp(self.I1, idx, e)
        dbl = self._interp(self.I2, idx, tca_unix) - self._interp(self.I2, idx, e) - (tca_unix - e) * I1e
        return self.coef[idx] * np.maximum(dbl, 0.0)

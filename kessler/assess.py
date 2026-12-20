"""Turn raw close approaches into assessed conjunctions.

For each encounter (object i, object j, TCA, states at TCA):
  1. propagation time since each object's TLE epoch,
  2. 1-sigma RTN errors from the uncertainty model (+ storm widening),
     optionally after the ML model has corrected the mean positions,
  3. 3x3 covariances rotated into the inertial (TEME) frame and summed,
  4. projection into the encounter plane and Pc (Foster), plus the
     no-storm Pc for comparison and SOCRATES-style max Pc,
  5. labels: risk level, pair type, intra-fleet, co-located, slow encounter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .probability.pc import encounter_frame, pc_auto, project
from .timeutil import to_unix
from .uncertainty.model import UncertaintyModel, class_keys
from .uncertainty.residuals import rtn_basis
from .uncertainty.storm import StormWidener

STATE_COLS = ["r1x", "r1y", "r1z", "v1x", "v1y", "v1z", "r2x", "r2y", "r2z", "v2x", "v2y", "v2z"]


def covariance_teme(sig_rtn: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(E,3,3): diag(sigma^2) in RTN rotated to the inertial frame."""
    B = rtn_basis(r, v)  # rows R,T,N
    D = np.zeros((len(sig_rtn), 3, 3))
    for k in range(3):
        D[:, k, k] = sig_rtn[:, k] ** 2
    return np.einsum("eki,ekl,elj->eij", B, D, B)


def pair_type(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    m = {"PAY": "PAY", "R/B": "RB", "DEB": "DEB"}
    a = np.array([m.get(x, "UNK") for x in t1])
    b = np.array([m.get(x, "UNK") for x in t2])
    lo = np.where(a <= b, a, b)
    hi = np.where(a <= b, b, a)
    return np.char.add(np.char.add(lo.astype(str), "-"), hi.astype(str))


def assess(
    enc: pd.DataFrame,
    cat_df: pd.DataFrame,
    model: UncertaintyModel,
    storm: StormWidener | None,
    corrector=None,
    batch: int = 250_000,
) -> pd.DataFrame:
    if len(enc) == 0:
        return enc.assign(pc=[], risk=[])
    keys = class_keys(cat_df)
    epoch_unix = to_unix(cat_df["EPOCH"])
    norad = cat_df["NORAD_CAT_ID"].to_numpy()
    hbr_km = cat_df["HBR_M"].to_numpy() / 1000.0
    out_parts = []
    for s in range(0, len(enc), batch):
        e = enc.iloc[s : s + batch].copy()
        i = e["i"].to_numpy()
        j = e["j"].to_numpy()
        tca = e["tca_unix"].to_numpy()
        st = e[STATE_COLS].to_numpy()
        r1, v1, r2, v2 = st[:, 0:3], st[:, 3:6], st[:, 6:9], st[:, 9:12]
        dt1 = (tca - epoch_unix[i]) / 86400.0
        dt2 = (tca - epoch_unix[j]) / 86400.0
        if corrector is not None and corrector.active:
            r1c = corrector.correct(i, tca, r1, v1, dt1)
            r2c = corrector.correct(j, tca, r2, v2, dt2)
            e["miss_ml_km"] = np.linalg.norm(r2c - r1c, axis=1)
        else:
            r1c, r2c = r1, r2
        s1 = model.sigma(keys[i], norad[i], dt1)
        s2 = model.sigma(keys[j], norad[j], dt2)
        base1, base2 = s1.copy(), s2.copy()
        if storm is not None:
            x1 = storm.intrack_km(i, epoch_unix[i], tca)
            x2 = storm.intrack_km(j, epoch_unix[j], tca)
            s1[:, 1] = np.hypot(s1[:, 1], x1)
            s2[:, 1] = np.hypot(s2[:, 1], x2)
            e["storm_km_1"] = x1
            e["storm_km_2"] = x2
        C = covariance_teme(s1, r1c, v1) + covariance_teme(s2, r2c, v2)
        Cb = covariance_teme(base1, r1c, v1) + covariance_teme(base2, r2c, v2)
        dr = r2c - r1c
        dv = v2 - v1
        P = encounter_frame(dr, dv)
        m2d, C2 = project(P, dr, C)
        _, C2b = project(P, dr, Cb)
        hbr = hbr_km[i] + hbr_km[j]
        e["hbr_m"] = hbr * 1000.0
        e["pc"] = pc_auto(m2d, C2, hbr)
        e["pc_no_storm"] = pc_auto(m2d, C2b, hbr)
        # Miss vector in the primary's RTN frame (what operators look at).
        B = rtn_basis(r1, v1)
        rtn = np.einsum("eij,ej->ei", B, r2 - r1)
        e["dR_km"], e["dT_km"], e["dN_km"] = rtn[:, 0], rtn[:, 1], rtn[:, 2]
        e["sig1_R"], e["sig1_T"], e["sig1_N"] = s1[:, 0], s1[:, 1], s1[:, 2]
        e["sig2_R"], e["sig2_T"], e["sig2_N"] = s2[:, 0], s2[:, 1], s2[:, 2]
        e["bplane_x"], e["bplane_z"] = m2d[:, 0], m2d[:, 1]
        e["C2_xx"], e["C2_xz"], e["C2_zz"] = C2[:, 0, 0], C2[:, 0, 1], C2[:, 1, 1]
        e["dt1_days"], e["dt2_days"] = dt1, dt2
        out_parts.append(e)
    out = pd.concat(out_parts, ignore_index=True)
    i = out["i"].to_numpy()
    j = out["j"].to_numpy()
    con = cat_df["CONSTELLATION"].to_numpy()
    man = cat_df["MANEUVERABLE"].to_numpy()
    out["norad_1"] = norad[i]
    out["norad_2"] = norad[j]
    out["pair_type"] = pair_type(cat_df["OBJECT_TYPE"].to_numpy()[i], cat_df["OBJECT_TYPE"].to_numpy()[j])
    same_fleet = pd.notna(con[i]) & (con[i] == con[j])
    out["intra_fleet"] = same_fleet & man[i] & man[j]
    out["colocated"] = (out["rel_speed_km_s"] < 0.002) & (out["miss_km"] < 1.0)
    out["slow"] = out["rel_speed_km_s"] < 0.1  # 2D Pc assumption weakens
    out["maneuverable"] = man[i] | man[j]
    out["risk"] = np.select(
        [out["pc"] >= 1e-4, out["pc"] >= 1e-6], ["red", "yellow"], default="green"
    )  # thresholds used by most operators
    return out

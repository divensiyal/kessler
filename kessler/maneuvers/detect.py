"""Detecting unannounced manoeuvres from new element sets.

Every time an object gets a new TLE we ask: "is this where the previous
TLE said it would be?" Natural motion (gravity, drag) is what SGP4 already
models, so a big disagreement means something changed the orbit: a
thruster firing, a breakup, or a bad orbit fit.

For each new set b with a previous set a:
  1. Position test: propagate a to b's epoch; the residual in RTN, divided
     by the expected TLE error after that much time (uncertainty model),
     gives a Mahalanobis distance d. Normal TLE-to-TLE noise gives d ~ 1-3.
  2. Element test: change in semi-major axis beyond what drag explains
     (expected decay from the TLE's own mean-motion derivative), change
     in inclination, and in eccentricity.
  3. Anomaly score: an Isolation Forest over the normalised features of
     all new sets in this run ranks how unusual each change is relative
     to everything else that moved in the same batch.
Flag = strong position residual AND an element jump (rules), or an
Isolation-Forest outlier with a large residual. Delta-v is estimated from
the element jumps (dv = v*da/2a in-plane, v*di for a plane change).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from overhead.orbits import to_satrec
from sklearn.ensemble import IsolationForest

from ..screening.ephemeris import jd_fr
from ..uncertainty.model import UncertaintyModel, class_keys
from ..uncertainty.residuals import ELEMENT_COLS, elements_from_row, rtn_basis

MU = 398600.4418
RE = 6378.137


def _sma(n_rev_day):
    n = np.asarray(n_rev_day) * 2 * np.pi / 86400.0
    return np.cbrt(MU / n**2)


def detect_maneuvers(
    new_rows: pd.DataFrame,
    history_before: pd.DataFrame,
    catalog_df: pd.DataFrame,
    model: UncertaintyModel,
    now: pd.Timestamp,
    d_threshold: float = 6.0,
) -> pd.DataFrame:
    if len(new_rows) == 0 or len(history_before) == 0:
        return pd.DataFrame()
    meta = catalog_df.set_index("NORAD_CAT_ID")
    prev = history_before.sort_values("EPOCH").groupby("NORAD_CAT_ID").tail(1).set_index("NORAD_CAT_ID")
    nb = new_rows[new_rows["NORAD_CAT_ID"].isin(prev.index) & new_rows["NORAD_CAT_ID"].isin(meta.index)]
    nb = nb.sort_values("EPOCH").groupby("NORAD_CAT_ID").tail(1)
    rows = []
    for rec in nb[ELEMENT_COLS].to_dict("records"):
        norad = rec["NORAD_CAT_ID"]
        a_rec = prev.loc[norad]
        ta, tb = pd.Timestamp(a_rec["EPOCH"]), pd.Timestamp(rec["EPOCH"])
        dt = (tb - ta).total_seconds() / 86400.0
        if dt <= 0.01 or dt > 10:
            continue
        try:
            sa = to_satrec(elements_from_row({**a_rec.to_dict(), "NORAD_CAT_ID": norad}))
            sb = to_satrec(elements_from_row(rec))
        except Exception:
            continue
        jd, fr = jd_fr(tb.to_pydatetime())
        ea, ra, _ = sa.sgp4(jd, fr)
        eb, rb, vb = sb.sgp4(jd, fr)
        if ea or eb:
            continue
        d = rtn_basis(np.array(rb), np.array(vb))[0] @ (np.array(ra) - np.array(rb))
        pair = (a_rec["MEAN_MOTION"], rec["MEAN_MOTION"], a_rec["INCLINATION"], rec["INCLINATION"])
        ecc = (a_rec["ECCENTRICITY"], rec["ECCENTRICITY"], a_rec["MEAN_MOTION_DOT"])
        rows.append((norad, ta, tb, dt, *d, *pair, *ecc))
    if not rows:
        return pd.DataFrame()
    cols = ["NORAD_CAT_ID", "epoch_prev", "epoch_new", "dt_days", "dR", "dT", "dN", "n_a", "n_b", "i_a", "i_b",
            "e_a", "e_b", "ndot_a"]  # fmt: skip
    df = pd.DataFrame(rows, columns=cols)
    m = meta.loc[df["NORAD_CAT_ID"]].reset_index()
    keys = class_keys(m)
    sig = model.sigma(keys, df["NORAD_CAT_ID"].to_numpy(), df["dt_days"].to_numpy())
    z = df[["dR", "dT", "dN"]].to_numpy() / sig
    df["mahalanobis"] = np.sqrt((z**2).sum(axis=1))
    a_a, a_b = _sma(df["n_a"]), _sma(df["n_b"])
    n_rad = df["n_a"].to_numpy() * 2 * np.pi / 86400.0
    ndot = 2 * np.maximum(df["ndot_a"].to_numpy(), 0) * 2 * np.pi / 86400.0**2
    expected_da = -(2 / 3) * a_a * ndot / n_rad * df["dt_days"].to_numpy() * 86400.0
    df["da_km"] = a_b - a_a - expected_da
    df["di_deg"] = df["i_b"] - df["i_a"]
    df["de"] = df["e_b"] - df["e_a"]
    v = np.sqrt(MU / a_a)
    dv_a = v * np.abs(df["da_km"]) / (2 * a_a)
    dv_i = v * np.abs(np.radians(df["di_deg"]))
    df["dv_est_m_s"] = 1000.0 * np.hypot(dv_a, dv_i)
    sig_r = sig[:, 0]
    jump = (np.abs(df["da_km"]) > np.maximum(0.15, 3 * sig_r)) | (np.abs(df["di_deg"]) > 0.004)
    rule = (df["mahalanobis"] > d_threshold) & jump
    feats = np.column_stack(
        [np.log1p(df["mahalanobis"]), np.log1p(np.abs(df["da_km"]) / np.maximum(sig_r, 1e-3)),
         np.log1p(np.abs(df["di_deg"]) * 1000), np.log1p(np.abs(df["de"]) * 1e5), df["dt_days"]]
    )  # fmt: skip
    if len(df) >= 50:
        iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(feats)
        df["anomaly_score"] = -iso.score_samples(feats)  # higher = more unusual
        thr = np.quantile(df["anomaly_score"], 0.995)
        iso_flag = (df["anomaly_score"] >= thr) & (df["mahalanobis"] > d_threshold * 0.75)
    else:
        df["anomaly_score"] = np.nan
        iso_flag = pd.Series(False, index=df.index)
    df["flagged"] = rule | iso_flag
    df["method"] = np.where(rule & iso_flag, "rules+iforest", np.where(rule, "rules", "iforest"))
    df["kind"] = np.select(
        [dv_i > 1.5 * dv_a, df["da_km"] > 0, df["da_km"] <= 0], ["plane change", "orbit raise", "orbit lower"], "other"
    )
    df["OBJECT_NAME"] = m["OBJECT_NAME"].to_numpy()
    df["OBJECT_TYPE"] = m["OBJECT_TYPE"].to_numpy()
    df["OPERATOR"] = m["OPERATOR"].to_numpy()
    df["CONSTELLATION"] = m["CONSTELLATION"].to_numpy()
    df["maneuverable"] = m["MANEUVERABLE"].to_numpy()
    df.loc[df["flagged"] & ~df["maneuverable"], "kind"] = "unexplained change (object cannot manoeuvre)"
    df["routine"] = df["CONSTELLATION"].notna() & df["maneuverable"]  # constellations station-keep constantly
    df["detected_at"] = now
    df["latency_h"] = (now - df["epoch_new"]).dt.total_seconds() / 3600.0
    df["altitude_km"] = a_b - RE
    return df

"""Validation against CelesTrak SOCRATES Plus.

SOCRATES screens active payloads against the full catalog for the next
7 days (5 km threshold, intra-fleet operational pairs excluded) and
publishes every conjunction as CSV. Comparing like with like:
  * only SOCRATES events whose TCA falls in our screening window and whose
    two objects are both in our catalog can be checked ("covered");
  * an event matches if we have the same pair with TCA within +/-2 min;
  * for matches we compare TCA, miss distance and relative speed, and
    recompute SOCRATES' MAX_PROB method on our geometry (fixed-shape
    covariance with 100/300/100 m radial/in-track/cross-track sigmas,
    scaled to maximise Pc) to check the probability code end to end.
Differences are expected from different element-set snapshots (SOCRATES
runs on its own schedule), their exclusions, and their catalog coverage.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ..assess import covariance_teme
from ..probability.pc import encounter_frame, pc_max, project
from ..timeutil import to_unix

COLS = ["NORAD_CAT_ID_1", "OBJECT_NAME_1", "DSE_1", "NORAD_CAT_ID_2", "OBJECT_NAME_2", "DSE_2", "TCA", "TCA_RANGE",
        "TCA_RELATIVE_SPEED", "MAX_PROB", "DILUTION"]  # fmt: skip


def parse_socrates(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"SOCRATES CSV missing {missing}")
    df["TCA"] = pd.to_datetime(df["TCA"], utc=True, format="ISO8601")
    for c in ("TCA_RANGE", "TCA_RELATIVE_SPEED", "MAX_PROB", "DILUTION", "DSE_1", "DSE_2"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["a"] = np.minimum(df["NORAD_CAT_ID_1"], df["NORAD_CAT_ID_2"]).astype("int64")
    df["b"] = np.maximum(df["NORAD_CAT_ID_1"], df["NORAD_CAT_ID_2"]).astype("int64")
    df["tca_unix"] = to_unix(df["TCA"])
    return df


def socrates_max_pc(r1, v1, r2, v2, hbr_km) -> np.ndarray:
    sig = np.tile(np.array([0.1, 0.3, 0.1]), (len(r1), 1))
    C = covariance_teme(sig, r1, v1) + covariance_teme(sig, r2, v2)
    dr = r2 - r1
    P = encounter_frame(dr, v2 - v1)
    m, C2 = project(P, dr, C)
    pmax, _ = pc_max(m, C2, hbr_km)
    return pmax


def compare(
    ours: pd.DataFrame, soc: pd.DataFrame, catalog_df: pd.DataFrame, t_start: float, t_end: float, tol_s: float = 120
) -> dict:
    catalog_norad = catalog_df["NORAD_CAT_ID"].to_numpy()
    epoch = pd.Series(to_unix(catalog_df["EPOCH"]), index=catalog_norad)
    soc = soc[(soc["tca_unix"] >= t_start) & (soc["tca_unix"] < t_end)]
    in_cat = np.isin(soc["a"], catalog_norad) & np.isin(soc["b"], catalog_norad)
    covered = soc[in_cat].reset_index(drop=True)
    # Did SOCRATES use the same element sets we did? Its epoch = TCA - DSE.
    e1 = covered["tca_unix"] - covered["DSE_1"] * 86400
    e2 = covered["tca_unix"] - covered["DSE_2"] * 86400
    same = (np.abs(e1 - epoch.reindex(covered["NORAD_CAT_ID_1"]).to_numpy()) < 120) & (
        np.abs(e2 - epoch.reindex(covered["NORAD_CAT_ID_2"]).to_numpy()) < 120
    )  # DSE has 3 decimals (86 s)
    covered["same_tle"] = same.to_numpy()
    covered["fast"] = covered["TCA_RELATIVE_SPEED"] > 0.1  # excludes docked / co-orbiting pairs
    o = ours.copy()
    o["a"] = np.minimum(o["norad_1"], o["norad_2"])
    o["b"] = np.maximum(o["norad_1"], o["norad_2"])
    o = o.reset_index(drop=True)
    o["_k"] = np.arange(len(o))
    m = covered.reset_index().merge(o[["a", "b", "tca_unix", "_k"]], on=["a", "b"], how="left", suffixes=("", "_o"))
    m["dt"] = (m["tca_unix_o"] - m["tca_unix"]).abs()
    m = m[m["dt"] <= tol_s].sort_values("dt").drop_duplicates("index")
    matched = m.merge(o.drop(columns=["a", "b", "tca_unix"]), on="_k")
    hit = covered.index.isin(m["index"])

    def rate(mask):
        return round(float(hit[mask].mean()), 4) if mask.any() else None

    fast = covered["fast"].to_numpy()
    same_np = covered["same_tle"].to_numpy()
    res = {
        "socrates_events_in_window": int(len(soc)),
        "covered_events": int(len(covered)),
        "coverage": round(len(covered) / max(len(soc), 1), 4),
        "matched": int(hit.sum()),
        "recall_covered": rate(np.ones(len(covered), dtype=bool)),
        "recall_fast": rate(fast),
        "same_tle_events": int((fast & same_np).sum()),
        "recall_same_tle": rate(fast & same_np),
        "recall_different_tle": rate(fast & ~same_np),
    }
    if len(matched):
        matched = matched[matched["fast"]]
        dtca = (matched["tca_unix_o"] - matched["tca_unix"]).to_numpy()
        drng = (matched["miss_km"] - matched["TCA_RANGE"]).to_numpy() * 1000

        def stats(x):
            x = np.abs(x)
            return {"median_abs": float(np.median(x)), "p90_abs": float(np.quantile(x, 0.9))} if len(x) else None

        st_mask = matched["same_tle"].to_numpy()
        res.update(
            tca_diff_s=stats(dtca),
            range_diff_m=stats(drng),
            range_diff_m_same_tle=stats(drng[st_mask]),
            range_diff_m_different_tle=stats(drng[~st_mask]),
            tca_diff_s_same_tle=stats(dtca[st_mask]),
        )
        st = matched[["r1x", "r1y", "r1z", "v1x", "v1y", "v1z", "r2x", "r2y", "r2z", "v2x", "v2y", "v2z"]].to_numpy()
        sel = np.flatnonzero(st_mask)[:20000]
        if len(sel) > 10:
            ours_max = socrates_max_pc(st[sel, 0:3], st[sel, 3:6], st[sel, 6:9], st[sel, 9:12],
                                       matched["hbr_m"].to_numpy()[sel] / 1000.0)  # fmt: skip
            theirs = matched["MAX_PROB"].to_numpy()[sel]
            good = (ours_max > 0) & (theirs > 0) & (ours_max < 1) & (theirs < 1)
            if good.sum() > 10:
                lo, lt = np.log10(ours_max[good]), np.log10(theirs[good])
                res["max_prob_same_tle"] = {
                    "spearman": float(pd.Series(lo).corr(pd.Series(lt), method="spearman")),
                    "median_log10_ratio": float(np.median(lo - lt)),
                    "n": int(good.sum()),
                    "note": "ratio reflects different hard-body radii (ours from radar cross-section)",
                }
        rng = np.random.default_rng(0)
        pick = rng.choice(len(matched), size=min(600, len(matched)), replace=False)
        res["scatter"] = [
            {"ours_km": round(float(matched["miss_km"].iloc[k]), 4), "socrates_km": float(matched["TCA_RANGE"].iloc[k]),
             "same_tle": bool(st_mask[k])}
            for k in pick
        ]  # fmt: skip
    missed = covered[~hit & covered["fast"]]
    res["missed_examples"] = [
        {"a": int(r.a), "b": int(r.b), "names": f"{r.OBJECT_NAME_1} / {r.OBJECT_NAME_2}", "tca": r.TCA.isoformat(),
         "range_km": float(r.TCA_RANGE), "same_tle": bool(r.same_tle)}
        for r in missed.sort_values("TCA_RANGE").head(15).itertuples()
    ]  # fmt: skip
    return res


def replay(soc: pd.DataFrame, history: pd.DataFrame, max_events: int = 3000, seed: int = 0) -> dict:
    """Recompute SOCRATES events with the exact element sets SOCRATES used.

    SOCRATES's epoch for each object is TCA - DSE. If our rolling history
    holds an element set with that epoch, we propagate both objects to the
    SOCRATES TCA, take one linear step to the true closest approach, and
    compare miss distances: this isolates the screening maths from
    differences in input data.
    """
    from overhead.orbits import to_satrec

    from ..screening.ephemeris import jd_fr
    from ..uncertainty.residuals import ELEMENT_COLS, elements_from_row

    if len(history) == 0 or len(soc) == 0:
        return {"events": 0}
    h = history.copy()
    h["epoch_unix"] = to_unix(h["EPOCH"])
    by_id = {k: g for k, g in h.groupby("NORAD_CAT_ID")}
    fast = soc[soc["TCA_RELATIVE_SPEED"] > 0.1]
    fast = fast.sample(min(len(fast), max_events * 3), random_state=seed)
    out = []
    for r in fast.itertuples():
        recs = []
        for nid, dse in ((r.NORAD_CAT_ID_1, r.DSE_1), (r.NORAD_CAT_ID_2, r.DSE_2)):
            g = by_id.get(int(nid))
            if g is None:
                break
            want = r.tca_unix - dse * 86400
            k = np.argmin(np.abs(g["epoch_unix"].to_numpy() - want))
            if abs(g["epoch_unix"].iloc[k] - want) > 120:
                break
            recs.append(g.iloc[k][ELEMENT_COLS].to_dict())
        if len(recs) < 2:
            continue
        s1, s2 = (to_satrec(elements_from_row(x)) for x in recs)
        t = r.tca_unix
        for _ in range(3):  # Newton steps on d|dr|^2/dt = 0 using SGP4 directly
            jd, fr = jd_fr(pd.Timestamp(t, unit="s", tz="UTC").to_pydatetime())
            _, a1, b1 = s1.sgp4(jd, fr)
            _, a2, b2 = s2.sgp4(jd, fr)
            dr, dv = np.subtract(a2, a1), np.subtract(b2, b1)
            t -= float(dr @ dv / (dv @ dv))
        out.append((float(np.linalg.norm(dr)), float(r.TCA_RANGE), t - r.tca_unix))
        if len(out) >= max_events:
            break
    if not out:
        return {"events": 0, "note": "history does not yet hold the element sets SOCRATES used"}
    arr = np.array(out)
    d = np.abs(arr[:, 0] - arr[:, 1]) * 1000
    return {
        "events": len(out),
        "range_diff_m": {"median_abs": float(np.median(d)), "p90_abs": float(np.quantile(d, 0.9))},
        "tca_diff_s": {"median_abs": float(np.median(np.abs(arr[:, 2])))},
    }

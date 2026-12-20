"""Write the precomputed results the website reads (static files on GitHub Pages).

objects.bin   Float32 x 12 per object - orbit elements for GPU propagation:
              a(km) e i RAAN argp M0 (rad) | RAANdot argpdot n (rad/s) | type flags hbr
              Elements are *osculating* at t_ref (computed from the SGP4 state
              at that instant, so positions match SGP4 exactly at t_ref) plus
              J2 secular rates; the vertex shader solves Kepler's equation per
              object per frame. Refreshed every 2 hours, so drift stays small.
objects.json  names, ids, types, operators (row-aligned with objects.bin)
conjunctions.json, events/<id>.json, summary.json, maneuvers.json,
launches.json, validation.json, spaceweather.json, model.json,
status.json, runs.json, manifest.json
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..assess import STATE_COLS
from ..screening.ephemeris import jd_fr_grid

MU = 398600.4418
RE = 6378.137
J2 = 1.08262668e-3
TYPE_CODE = {"PAY": 0, "R/B": 1, "DEB": 2}
FLAG_MANEUVERABLE, FLAG_RISKY, FLAG_MANEUVERED, FLAG_RED = 1, 2, 4, 8


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def write_json(path: Path, data, gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(data), separators=(",", ":"), allow_nan=False)
    if gz:
        path.with_suffix(path.suffix + ".gz").write_bytes(gzip.compress(text.encode(), 6))
    path.write_text(text)


def osculating(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(N,6) a, e, i, RAAN, argp, M from position/velocity (km, km/s)."""
    rn = np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=1)
    n_vec = np.stack([-h[:, 1], h[:, 0], np.zeros(len(h))], axis=1)
    nn = np.linalg.norm(n_vec, axis=1)
    e_vec = (np.cross(v, h) / MU) - r / rn[:, None]
    e = np.linalg.norm(e_vec, axis=1)
    energy = 0.5 * np.einsum("ij,ij->i", v, v) - MU / rn
    a = -MU / (2 * energy)
    inc = np.arccos(np.clip(h[:, 2] / hn, -1, 1))
    raan = np.arctan2(n_vec[:, 1], n_vec[:, 0]) % (2 * np.pi)
    safe_n = np.where(nn > 1e-9, nn, 1.0)
    safe_e = np.where(e > 1e-9, e, 1.0)
    argp = np.arccos(np.clip(np.einsum("ij,ij->i", n_vec, e_vec) / (safe_n * safe_e), -1, 1))
    argp = np.where(e_vec[:, 2] < 0, 2 * np.pi - argp, argp)
    nu = np.arccos(np.clip(np.einsum("ij,ij->i", e_vec, r) / (safe_e * rn), -1, 1))
    nu = np.where(np.einsum("ij,ij->i", r, v) < 0, 2 * np.pi - nu, nu)
    # near-circular: measure from the node; equatorial: from x axis
    circ = e < 1e-7
    u = np.arccos(np.clip(np.einsum("ij,ij->i", n_vec, r) / (safe_n * rn), -1, 1))
    u = np.where(r[:, 2] < 0, 2 * np.pi - u, u)
    argp = np.where(circ, 0.0, argp)
    nu = np.where(circ, u, nu)
    E = 2 * np.arctan2(np.sqrt(np.maximum(1 - e, 0)) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    M = (E - e * np.sin(E)) % (2 * np.pi)
    return np.stack([a, e, inc, raan, argp, M], axis=1)


def j2_rates(n_rev_day, e, inc_deg) -> np.ndarray:
    n = np.asarray(n_rev_day) * 2 * np.pi / 86400.0
    a = np.cbrt(MU / n**2)
    e = np.asarray(e)
    i = np.radians(inc_deg)
    p = a * (1 - e**2)
    k = 1.5 * J2 * (RE / p) ** 2
    raan_dot = -k * n * np.cos(i)
    argp_dot = 0.5 * k * n * (5 * np.cos(i) ** 2 - 1)
    m_dot = n * (1 + 0.5 * k * np.sqrt(1 - e**2) * (3 * np.cos(i) ** 2 - 1))
    return np.stack([raan_dot, argp_dot, m_dot], axis=1)


def export_objects(out: Path, cat_df: pd.DataFrame, sats, t_ref: datetime, flags: np.ndarray) -> dict:
    jd, fr = jd_fr_grid(t_ref, 1, 60.0)
    err, r, v = sats.sgp4(jd, fr)
    r, v = r[:, 0, :], v[:, 0, :]
    ok = (err[:, 0] == 0) & np.isfinite(r).all(axis=1)
    el = osculating(np.where(ok[:, None], r, [[7000.0, 0, 0]]), np.where(ok[:, None], v, [[0, 7.5, 0]]))
    rates = j2_rates(cat_df["MEAN_MOTION"], cat_df["ECCENTRICITY"], cat_df["INCLINATION"])
    arr = np.zeros((len(cat_df), 12), dtype=np.float32)
    arr[:, 0:6] = el
    arr[:, 6:9] = rates
    arr[:, 9] = [TYPE_CODE.get(t, 3) for t in cat_df["OBJECT_TYPE"]]
    arr[:, 10] = flags
    arr[:, 11] = cat_df["HBR_M"].to_numpy()
    arr[~ok, 0] = 0.0  # a = 0 tells the shader to hide the object
    (out / "objects.bin").write_bytes(arr.tobytes())
    meta = {
        "t_ref": t_ref.isoformat(),
        "count": len(cat_df),
        "stride": 12,
        "norad": cat_df["NORAD_CAT_ID"].astype(int).tolist(),
        "name": cat_df["OBJECT_NAME"].fillna("").tolist(),
        "intl": cat_df["OBJECT_ID"].fillna("").tolist(),
        "cat": cat_df["CATEGORY"].fillna("Unknown").tolist(),
        "operator": cat_df["OPERATOR"].fillna("").tolist(),
        "constellation": cat_df["CONSTELLATION"].fillna("").tolist(),
        "perigee": cat_df["PERIGEE_KM"].round(1).tolist(),
        "apogee": cat_df["APOGEE_KM"].round(1).tolist(),
        "incl": cat_df["INCLINATION"].round(3).tolist(),
        "epoch_age_d": cat_df["EPOCH_AGE_D"].round(3).tolist(),
    }
    write_json(out / "objects.json", meta)
    return {"objects": len(cat_df), "hidden": int((~ok).sum())}


def event_id(row) -> str:
    return f"{int(row.norad_1)}-{int(row.norad_2)}-{int(row.tca_unix)}"


CONJ_FIELDS = [
    "miss_km", "rel_speed_km_s", "pc", "pc_no_storm", "dR_km", "dT_km", "dN_km", "hbr_m", "dt1_days", "dt2_days",
    "sig1_R", "sig1_T", "sig1_N", "sig2_R", "sig2_T", "sig2_N",
]  # fmt: skip


def select_for_export(assessed: pd.DataFrame, top: int) -> pd.DataFrame:
    main = assessed[~assessed["colocated"] & ~assessed["intra_fleet"]]
    sel = main.sort_values(["pc", "miss_km"], ascending=[False, True]).head(top)
    fleet = (
        assessed[assessed["intra_fleet"] & ~assessed["colocated"]].sort_values("pc", ascending=False).head(top // 10)
    )
    return pd.concat([sel, fleet]).drop_duplicates(subset=["i", "j", "tca_unix"])


def conjunction_rows(sel: pd.DataFrame, cat_df: pd.DataFrame, plans: dict, details: set) -> list[dict]:
    names = cat_df["OBJECT_NAME"].fillna("").to_numpy()
    out = []
    for r in sel.itertuples():
        eid = event_id(r)
        rec = {
            "id": eid, "i": int(r.i), "j": int(r.j), "norad_1": int(r.norad_1), "norad_2": int(r.norad_2),
            "name_1": names[r.i], "name_2": names[r.j],
            "tca": pd.Timestamp(r.tca_unix, unit="s", tz="UTC").isoformat(),
            "risk": r.risk, "pair_type": r.pair_type, "intra_fleet": bool(r.intra_fleet), "slow": bool(r.slow),
            "maneuverable": bool(r.maneuverable), "detail": eid in details,
        }  # fmt: skip
        for f in CONJ_FIELDS:
            rec[f] = float(getattr(r, f))
        if hasattr(r, "miss_ml_km") and pd.notna(getattr(r, "miss_ml_km", np.nan)):
            rec["miss_ml_km"] = float(r.miss_ml_km)
        if hasattr(r, "storm_km_1"):
            rec["storm_km"] = float(max(r.storm_km_1, r.storm_km_2))
        p = plans.get(eid)
        if p is not None:
            rec["plan"] = {
                k: p[k] for k in ("feasible", "maneuvering", "dv_m_s", "lead_orbits", "pc_after", "miss_after_km")
            }
        out.append(rec)
    return out


def event_detail(r, cat_df: pd.DataFrame, sats_pair, plan: dict | None, window_s: float = 900, step_s: float = 10):
    """Positions of both objects around TCA (TEME km) + encounter-plane geometry."""
    t0 = pd.Timestamp(r.tca_unix - window_s, unit="s", tz="UTC").floor("us").to_pydatetime()
    n = int(2 * window_s / step_s) + 1
    jd, fr = jd_fr_grid(t0, n, step_s)
    _, pos, _ = sats_pair.sgp4(jd, fr)
    d = np.linalg.norm(pos[1] - pos[0], axis=1)
    row = cat_df.iloc[[r.i, r.j]]
    return {
        "id": event_id(r),
        "tca": pd.Timestamp(r.tca_unix, unit="s", tz="UTC").isoformat(),
        "t0": t0.isoformat(),
        "step_s": step_s,
        "objects": [
            {
                "norad": int(o.NORAD_CAT_ID),
                "name": o.OBJECT_NAME,
                "type": o.OBJECT_TYPE,
                "category": o.CATEGORY,
                "operator": o.OPERATOR,
                "perigee_km": float(o.PERIGEE_KM),
                "apogee_km": float(o.APOGEE_KM),
                "inclination": float(o.INCLINATION),
                "epoch": pd.Timestamp(o.EPOCH).isoformat(),
                "hbr_m": float(o.HBR_M),
                "maneuverable": bool(o.MANEUVERABLE),
            }
            for o in row.itertuples()
        ],  # fmt: skip
        "path_1": pos[0].round(3).ravel().tolist(),
        "path_2": pos[1].round(3).ravel().tolist(),
        "distance_km": d.round(4).tolist(),
        "state_tca": [float(getattr(r, c)) for c in STATE_COLS],
        "bplane": {
            "miss": [float(r.bplane_x), float(r.bplane_z)],
            "C2": [[float(r.C2_xx), float(r.C2_xz)], [float(r.C2_xz), float(r.C2_zz)]],
            "hbr_km": float(r.hbr_m) / 1000.0,
        },  # fmt: skip
        "plan": plan,
    }


def summary(assessed: pd.DataFrame, cat_df: pd.DataFrame) -> dict:
    a = assessed[~assessed["colocated"]]
    alt = 0.5 * (cat_df["PERIGEE_KM"].to_numpy()[a["i"]] + cat_df["APOGEE_KM"].to_numpy()[a["i"]])
    bands = np.arange(200, 2050, 50)
    hist_alt = np.histogram(np.clip(alt, 200, 2000), bins=bands)[0]
    miss_bins = np.linspace(0, 10, 41)
    names = cat_df["OBJECT_NAME"].fillna("").to_numpy()
    counts = pd.concat([a["i"], a["j"]]).value_counts().head(15)
    nf = a[~a["intra_fleet"]]
    return {
        "encounters_total": int(len(assessed)),
        "encounters_assessed": int(len(a)),
        "intra_fleet": int(a["intra_fleet"].sum()),
        "colocated": int(assessed["colocated"].sum()),
        "by_risk": nf["risk"].value_counts().to_dict(),
        "by_pair_type": nf["pair_type"].value_counts().to_dict(),
        "under_1km": int((nf["miss_km"] < 1).sum()),
        "expected_collisions_week": float(nf["pc"].sum()),  # sum of Pc = expected number of collisions
        "expected_collisions_debris_debris": float(
            nf.loc[nf["pair_type"].isin(["DEB-DEB", "DEB-RB", "RB-RB", "DEB-UNK", "UNK-UNK"]), "pc"].sum()
        ),  # noqa: E501
        "storm_effect": {
            "pc_sum_with_storm": float(nf["pc"].sum()),
            "pc_sum_without": float(nf["pc_no_storm"].sum()),
            "events_raised_to_yellow_or_red": int(((nf["pc"] >= 1e-6) & (nf["pc_no_storm"] < 1e-6)).sum()),
            "events_lowered": int(((nf["pc"] < 1e-6) & (nf["pc_no_storm"] >= 1e-6)).sum()),
        },  # fmt: skip
        "altitude_hist": {"bins": bands.tolist(), "counts": hist_alt.tolist()},
        "miss_hist": {"bins": miss_bins.tolist(), "counts": np.histogram(nf["miss_km"], bins=miss_bins)[0].tolist()},
        "busiest_objects": [
            {"name": names[k], "norad": int(cat_df["NORAD_CAT_ID"].iloc[k]), "encounters": int(c)}
            for k, c in counts.items()
        ],  # fmt: skip
    }


def full_csv(path: Path, assessed: pd.DataFrame, cat_df: pd.DataFrame, max_rows: int = 400_000) -> int:
    a = assessed[~assessed["colocated"]].sort_values("pc", ascending=False).head(max_rows)
    df = pd.DataFrame(
        {
            "norad_1": a["norad_1"], "norad_2": a["norad_2"],
            "name_1": cat_df["OBJECT_NAME"].to_numpy()[a["i"]], "name_2": cat_df["OBJECT_NAME"].to_numpy()[a["j"]],
            "tca_utc": pd.to_datetime(a["tca_unix"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3],
            "miss_km": a["miss_km"].round(4), "rel_speed_km_s": a["rel_speed_km_s"].round(4),
            "pc": a["pc"].map(lambda x: f"{x:.3e}"), "risk": a["risk"], "pair_type": a["pair_type"],
            "intra_fleet": a["intra_fleet"],
        }
    )  # fmt: skip
    path.write_bytes(gzip.compress(df.to_csv(index=False).encode(), 6))
    return len(df)


def time_iso(t: datetime) -> str:
    return t.isoformat()


def horizon_end(t: datetime, days: float) -> datetime:
    return t + timedelta(days=days)

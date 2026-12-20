"""Manoeuvre detection, avoidance planning, launch geometry, export maths."""

import json

import numpy as np
import pandas as pd
from conftest import FIX, T0

from kessler.avoidance.planner import plan_avoidance, propagate
from kessler.launch.screen import launch_azimuth, parse_ll2, sun_sync_inclination, target_orbit
from kessler.maneuvers.detect import detect_maneuvers
from kessler.pipeline.export import j2_rates, osculating
from kessler.uncertainty.model import UncertaintyModel
from kessler.uncertainty.residuals import elements_from_row, rtn_basis, to_satrec
from kessler.validation.socrates import parse_socrates

COLS = [
    "NORAD_CAT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
]


def _advance(row: dict, minutes: float) -> dict:
    """Same orbit, later epoch: advance mean elements by SGP4's own secular rates."""
    sat = to_satrec(elements_from_row(row))
    out = dict(row)
    out["EPOCH"] = row["EPOCH"] + pd.Timedelta(minutes=minutes)
    out["MEAN_ANOMALY"] = (row["MEAN_ANOMALY"] + np.degrees(sat.mdot * minutes)) % 360
    out["RA_OF_ASC_NODE"] = (row["RA_OF_ASC_NODE"] + np.degrees(sat.nodedot * minutes)) % 360
    out["ARG_OF_PERICENTER"] = (row["ARG_OF_PERICENTER"] + np.degrees(sat.argpdot * minutes)) % 360
    return out


def test_maneuver_detector_flags_burns_not_natural_motion(catalog):
    df = catalog.df
    leo = df[(df.PERIGEE_KM > 450) & (df.PERIGEE_KM < 800) & (df.ECCENTRICITY < 0.01)].head(80)
    before, new = [], []
    for k, row in enumerate(leo[COLS].to_dict("records")):
        row["BSTAR"] = row["MEAN_MOTION_DOT"] = row["MEAN_MOTION_DDOT"] = 0.0
        before.append(row)
        nxt = _advance(row, 720.0)
        if k < 5:  # these five raised their orbit by ~2 km
            nxt["MEAN_MOTION"] -= 0.0045
        new.append(nxt)
    det = detect_maneuvers(pd.DataFrame(new), pd.DataFrame(before), df, UncertaintyModel(), pd.Timestamp(T0))
    flagged = set(det.loc[det.flagged, "NORAD_CAT_ID"])
    burned = set(leo.NORAD_CAT_ID.iloc[:5])
    assert burned <= flagged
    assert len(flagged - burned) <= 1
    raised = det[det.NORAD_CAT_ID.isin(burned)]
    assert (raised.da_km > 1.0).all() and (raised.dv_est_m_s > 0.5).all()


def test_avoidance_lowers_pc_with_small_along_track_burn():
    r1 = np.array([6928.0, 0.0, 0.0])
    v1 = np.array([0.0, 7.585 * np.cos(np.radians(53)), 7.585 * np.sin(np.radians(53))])
    v2 = np.array([0.0, 7.585 * np.cos(np.radians(-60)), 7.585 * np.sin(np.radians(-60))])
    r2 = r1 + np.array([0.03, 0.0, 0.0])  # 30 m radial miss
    C = np.diag([0.05, 0.3, 0.05]) ** 2 * 2
    plan = plan_avoidance(r1, v1, r2, v2, C, 0.01, tca_unix=1e6, now_unix=1e6 - 86400, target=1e-6)
    assert plan.feasible and plan.pc_before > 1e-4
    assert plan.pc_after <= 1.1e-6
    assert plan.dv_m_s < 0.5  # centimetres per second, not metres
    assert abs(plan.dv_rtn_m_s[1]) > 0.5 * plan.dv_m_s  # mostly along-track


def test_numerical_propagator_conserves_energy_over_an_orbit():
    s = np.array([7000.0, 0, 0, 0, 7.546, 0.0])
    end = propagate(s, 5800.0)
    e0 = 0.5 * s[3:] @ s[3:] - 398600.4418 / np.linalg.norm(s[:3])
    e1 = 0.5 * end[3:] @ end[3:] - 398600.4418 / np.linalg.norm(end[:3])
    assert abs(e1 - e0) < 1e-6  # equatorial orbit: J2 force is conservative


def test_osculating_elements_reproduce_state(catalog):
    sats = catalog.satrec_array()
    from kessler.screening.ephemeris import jd_fr_grid

    jd, fr = jd_fr_grid(T0, 1, 60)
    e, r, v = sats.sgp4(jd, fr)
    ok = e[:, 0] == 0
    el = osculating(r[ok, 0], v[ok, 0])
    a, ecc, i, raan, argp, M = el.T
    E = M.copy()
    for _ in range(30):
        E = M + ecc * np.sin(E)
    nu = 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(E / 2), np.sqrt(1 - ecc) * np.cos(E / 2))
    rad = a * (1 - ecc * np.cos(E))
    u = argp + nu
    x = rad * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(i))
    y = rad * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(i))
    z = rad * np.sin(u) * np.sin(i)
    err = np.linalg.norm(np.stack([x, y, z], 1) - r[ok, 0], axis=1)
    assert np.quantile(err, 0.99) < 0.01  # same position (to 10 m) at the reference time
    rates = j2_rates([15.0], [0.001], [97.6])
    assert abs(np.degrees(rates[0, 0]) * 86400 - 0.9856) < 0.1  # sun-synchronous RAAN drift ~0.9856 deg/day


def test_launch_geometry():
    assert abs(sun_sync_inclination(550) - 97.6) < 0.1
    az, inc = launch_azimuth(28.5, 51.6, southward=False)
    assert 40 < az < 50 and inc == 51.6
    az, inc = launch_azimuth(28.5, 10.0, southward=False)  # cannot reach i < latitude directly
    assert abs(az - 90) < 1e-6 and inc == 28.5
    lcs = parse_ll2(json.loads((FIX / "ll2_upcoming.json").read_text()))
    assert len(lcs) >= 10
    starlink = next(lc for lc in lcs if "Starlink" in lc.mission)
    assert target_orbit(starlink)["alt"] == 280.0


def test_socrates_parser():
    soc = parse_socrates((FIX / "socrates_sample.csv").read_text())
    assert len(soc) > 300 and soc["TCA_RANGE"].max() <= 5.0
    assert (soc["a"] <= soc["b"]).all()
    assert soc["tca_unix"].between(1.79e9, 1.81e9).all()


def test_rtn_basis_orthonormal():
    B = rtn_basis(np.array([[7000.0, 100, 50]]), np.array([[0.1, 7.5, 0.3]]))[0]
    assert np.allclose(B @ B.T, np.eye(3), atol=1e-12)


def test_ml_model_learns_drag_bias_out_of_time(catalog):
    """In-track error that grows with propagation time and Kp is learnable; tested on later TLEs only."""
    from kessler.ml.model import Corrector, train_error_model
    from kessler.spaceweather import KpSeries

    df = catalog.df[(catalog.df.PERIGEE_KM < 900) & (catalog.df.ECCENTRICITY < 0.02)].head(300)
    times = pd.date_range("2026-12-01", "2026-12-21", freq="3h", tz="UTC")
    kp = KpSeries(times, 2.0 + 3.0 * (np.sin(np.arange(len(times)) / 9.0) > 0.6))
    rng = np.random.default_rng(0)
    rows = []
    for rec in df.to_dict("records"):
        for _ in range(40):
            ta = pd.Timestamp("2026-12-02", tz="UTC") + pd.Timedelta(hours=float(rng.uniform(0, 400)))
            dt = float(rng.uniform(0.1, 4.0))
            tb = ta + pd.Timedelta(days=dt)
            kpm = kp.mean_between(np.array([ta.timestamp()]), np.array([tb.timestamp()]))[0]
            bias = -0.25 * dt**2 * (kpm - 1.5) * (900 - rec["PERIGEE_KM"]) / 400
            rows.append(
                {
                    "NORAD_CAT_ID": rec["NORAD_CAT_ID"],
                    "epoch_a": ta,
                    "epoch_b": tb,
                    "dt_days": dt,
                    "dR": rng.normal() * 0.1,
                    "dT": bias + rng.normal() * 0.2,
                    "dN": rng.normal() * 0.1,
                    **{k: rec[k] for k in COLS[2:]},
                }
            )
    res = pd.DataFrame(rows)
    model = train_error_model(res, catalog.df, kp, min_rows=1000)
    assert model.metrics["rows_test"] > 200
    assert model.active and model.metrics["improvement_median"] > 0.2
    corr = Corrector(model, catalog.df, kp)
    idx = np.array([catalog.df.index.get_loc(df.index[0])])
    r = np.array([[7000.0, 0, 0]])
    v = np.array([[0, 7.5, 0]])
    out = corr.correct(idx, np.array([pd.Timestamp("2026-12-12", tz="UTC").timestamp()]), r, v, np.array([3.0]))
    assert out.shape == (1, 3) and np.linalg.norm(out - r) > 0

import json
from datetime import timedelta

import numpy as np
import pandas as pd
from conftest import FIX, T0

from kessler.spaceweather import ap_to_kp, build_space_weather, g_scale, parse_noaa_45day, parse_noaa_kp_forecast, quiet
from kessler.uncertainty.model import PRIORS, UncertaintyModel
from kessler.uncertainty.storm import StormWidener, density_ratio, exospheric_temperature


def test_model_fit_recovers_synthetic_growth(catalog):
    df = catalog.df
    leo = df[(df.PERIGEE_KM > 500) & (df.PERIGEE_KM < 900) & (df.OBJECT_TYPE == "PAY") & (df.ECCENTRICITY < 0.05)]
    rng = np.random.default_rng(0)
    true = {"R": (0.05, 0.03, 0.01), "T": (0.2, 0.5, 0.3), "N": (0.06, 0.02, 0.0)}
    rows = []
    for norad in leo.NORAD_CAT_ID.to_numpy()[:150]:
        for dt in rng.uniform(0.1, 6.5, 30):
            s = {ax: np.sqrt(a**2 + (b * dt) ** 2 + (c * dt**2) ** 2) for ax, (a, b, c) in true.items()}
            rows.append(
                dict(
                    NORAD_CAT_ID=norad,
                    dt_days=dt,
                    dR=rng.normal() * s["R"],
                    dT=rng.normal() * s["T"],
                    dN=rng.normal() * s["N"],
                )
            )
    res = pd.DataFrame(rows)
    model = UncertaintyModel.fit(res, df)
    key = "LEO-mid|PAY"
    assert model.source.get(key) == "fit"
    for dt in (0.5, 2.0, 5.0):
        got = model.sigma(np.array([key]), np.array([0]), np.array([dt]))[0]
        want = [np.sqrt(a**2 + (b * dt) ** 2 + (c * dt**2) ** 2) for a, b, c in true.values()]
        assert np.all(np.abs(got / np.array(want) - 1) < 0.3)
    # unseen class falls back to priors
    s = model.sigma(np.array(["GEO|PAY"]), np.array([0]), np.array([0.0]))[0]
    assert abs(s[0] - PRIORS["GEO"]["R"][0]) < 1e-9
    assert json.loads(json.dumps(model.to_json()))  # serialisable


def test_space_weather_parsers():
    kp3 = parse_noaa_kp_forecast(json.loads((FIX / "noaa-planetary-k-index-forecast.json").read_text()))
    assert set(kp3["kind"]) >= {"observed", "predicted"}
    d45 = parse_noaa_45day(json.loads((FIX / "45-day-forecast.json").read_text()))
    assert {"ap", "f107"} <= set(d45.columns)
    sw = build_space_weather(kp3, d45, T0, 7, "noaa-swpc")
    assert sw.times[-1] >= pd.Timestamp(T0) + pd.Timedelta(days=7)
    assert np.isfinite(sw.kp).all()
    # The captured forecast had Kp 5 (G1) on 2026-12-20.
    assert any(s["g_scale"] >= 1 for s in sw.storms(T0))
    assert g_scale(5.0) == 1 and g_scale(4.67) == 0 and abs(ap_to_kp([48])[0] - 5) < 1e-9


def test_storm_widening(catalog):
    df = catalog.df
    hot = build_space_weather(
        pd.DataFrame({"time": pd.date_range(pd.Timestamp(T0) - pd.Timedelta(days=3), periods=100, freq="3h"),
                      "kp": [2.0] * 24 + [7.0] * 16 + [2.0] * 60, "kind": "predicted"}),
        None, T0, 7, "test")  # fmt: skip
    calm = quiet(T0)
    low = np.flatnonzero((df.PERIGEE_KM < 450).to_numpy() & (df.MEAN_MOTION_DOT > 0).to_numpy())
    high = np.flatnonzero((df.PERIGEE_KM > 1300).to_numpy())
    ep = np.full(len(df), T0.timestamp())
    tca = np.full(len(df), (T0 + timedelta(days=3)).timestamp())
    w_hot = StormWidener(hot, T0, df).intrack_km(np.arange(len(df)), ep, tca)
    w_calm = StormWidener(calm, T0, df).intrack_km(np.arange(len(df)), ep, tca)
    assert np.allclose(w_calm, 0)
    assert w_hot[low].mean() > 0.5  # km-level extra error for low LEO after a 2-day storm
    assert np.allclose(w_hot[high], 0)
    assert density_ratio(400, exospheric_temperature(90, 7), exospheric_temperature(90, 2)) > 2

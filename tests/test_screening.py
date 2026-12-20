"""The screening kernel must find every approach a brute-force search finds."""

from datetime import timedelta

import numpy as np
from conftest import T0

from kessler.screening.engine import ChunkJob, make_jobs, merge_results, screen_chunk
from kessler.screening.ephemeris import jd_fr, propagate_grid
from kessler.screening.kernel import brute_force_min


def test_catalog_builds(catalog):
    df = catalog.df
    assert len(df) > 600
    assert df["NORAD_CAT_ID"].is_unique
    assert (df["PERIGEE_KM"] > 80).all()
    assert set(df["OBJECT_TYPE"]) >= {"PAY", "DEB"}
    iss = df[df.NORAD_CAT_ID == 25544].iloc[0]
    assert iss.HBR_M == 55.0 and 380 < iss.PERIGEE_KM < 450


def test_hermite_interpolation_matches_sgp4(catalog):
    """Interpolated positions between 60 s samples agree with SGP4 (median < 1 m, worst < 10 m)."""
    sats = catalog.satrec_array()
    coarse = propagate_grid(sats, T0, 4, 60.0)
    fine = propagate_grid(sats, T0, 19, 10.0)
    from kessler.screening.kernel import _herm

    errs = []
    for i in np.flatnonzero(coarse.valid):
        err = 0.0
        for s in range(1, 6):
            for a in range(3):
                p, _ = _herm(coarse.r[0, i, a], coarse.v[0, i, a], coarse.r[1, i, a], coarse.v[1, i, a], s / 6, 60.0)
                err = max(err, abs(p - fine.r[s, i, a]))
        errs.append(err)
    assert np.median(errs) < 0.001
    assert max(errs) < 0.010  # worst case: very eccentric orbits near perigee


def test_kernel_matches_brute_force(catalog):
    sats = catalog.satrec_array()
    hours = 2.0
    job = ChunkJob(0, T0, hours, screen_km=10.0)
    res = screen_chunk(sats, job)
    found: dict[tuple[int, int], float] = {}
    for i, j, m in zip(res["i"], res["j"], res["miss_km"], strict=True):
        found[(int(i), int(j))] = min(m, found.get((int(i), int(j)), 1e9))
    eph = propagate_grid(sats, T0, int(hours * 60) + 1, 60.0)
    n = eph.r.shape[1]
    # Pre-filter pairs cheaply, then brute force at 1 s. A pair that gets within 10 km
    # mid-interval is at most 10 + 15.6 km/s * 30 s = 478 km apart at the nearest 60 s
    # sample, so a 480 km pre-filter keeps every pair that could qualify.
    r = eph.r
    checked = missing = 0
    for i in range(n):
        d = np.linalg.norm(r[:, i + 1 :, :] - r[:, i : i + 1, :], axis=2).min(axis=0)
        for jj in np.flatnonzero(d < 480.0):
            j = i + 1 + jj
            dmin, tmin = brute_force_min(eph.r, eph.v, 60.0, i, j, 60)
            edge = tmin < 5 or tmin > hours * 3600 - 5
            if dmin < 9.9 and not edge:
                checked += 1
                if (i, j) not in found:
                    missing += 1
                else:
                    # 1 s sampling can sit up to v_rel*0.5 s off the true minimum, so the
                    # refined (continuous) miss must be at most the sampled one.
                    assert found[(i, j)] <= dmin + 1e-3
    assert checked > 5
    assert missing == 0


def test_refined_tca_agrees_with_direct_sgp4(catalog):
    sats = catalog.satrec_array()
    res = screen_chunk(sats, ChunkJob(0, T0, 1.0))
    df = merge_results([res])
    assert len(df) > 0
    for row in df.head(20).itertuples():
        jd, fr = jd_fr(T0 + timedelta(seconds=row.tca_unix - T0.timestamp()))
        e, r, v = sats.sgp4(np.array([jd]), np.array([fr]))
        miss = np.linalg.norm(r[row.j, 0] - r[row.i, 0])
        assert abs(miss - row.miss_km) < 0.01  # 10 m


def test_jobs_cover_horizon():
    jobs = make_jobs(T0, 7, 6)
    assert len(jobs) == 28
    assert jobs[-1].start == T0 + timedelta(hours=162)
    assert ChunkJob.from_dict(jobs[3].to_dict()) == jobs[3]

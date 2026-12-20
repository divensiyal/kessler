"""Launch window screening (launch COLA, simplified).

Launch Library 2 gives each upcoming launch's pad, window and target orbit
class (LEO / SSO / GTO / ...), but not its trajectory. We estimate one:

 1. Target orbit: altitude and inclination from the orbit class, the
    mission name (crew/cargo to the ISS or Tiangong, Starlink) and, for
    sun-synchronous orbits, the J2 formula that makes the orbit plane turn
    360 deg per year.
 2. Launch azimuth from spherical trigonometry: sin(az) = cos(i)/cos(lat).
    A pad can't reach inclinations below its own latitude without a dogleg.
 3. Insertion: ~20 deg downrange (~2,200 km), ~9-12 min after liftoff, at the
    target altitude with orbital speed - a simple stand-in for the ascent.
 4. The vehicle's path after insertion is propagated (two-body + J2).
    Lifting off Delta seconds later produces the same path rotated by
    Earth's spin (omega_E * Delta) and shifted Delta seconds, because J2 is
    symmetric about the polar axis - so one trajectory serves every
    candidate liftoff time.
 5. Every candidate liftoff minute is screened against the catalog
    (positions from vectorized SGP4, a k-d tree per time step), using
    stand-off radii: 200 km from crewed stations, 25 km from everything else.

The output marks which minutes of each window are "closed" (would pass
too close). This is an educational estimate, not an operational COLA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sgp4.api import SatrecArray

from ..avoidance.planner import propagate
from ..screening.ephemeris import jd_fr_grid

MU = 398600.4418
RE = 6378.137
J2 = 1.08262668e-3
OMEGA_E = 7.2921159e-5  # rad/s
CREWED = {25544: "ISS", 48274: "Tiangong"}
ISS_WORDS = ("CREW", "DRAGON", "CYGNUS", "PROGRESS", "SOYUZ", "STARLINER", "HTV", "AXIOM", "DREAM CHASER", "CRS")
CSS_WORDS = ("SHENZHOU", "TIANZHOU", "MENGZHOU")


@dataclass
class Launch:
    id: str
    name: str
    mission: str
    provider: str
    rocket: str
    status: str
    net: datetime
    window_start: datetime
    window_end: datetime
    pad_lat: float
    pad_lon: float
    location: str
    orbit: str


def parse_ll2(data: dict) -> list[Launch]:
    out = []
    for r in data.get("results", []):
        try:
            m = r.get("mission") or {}
            orbit = ((m.get("orbit") or {}).get("abbrev")) or "N/A"
            out.append(
                Launch(
                    id=str(r["id"]), name=r["name"], mission=(m.get("name") or r["name"]),
                    provider=(r.get("launch_service_provider") or {}).get("name", ""),
                    rocket=((r.get("rocket") or {}).get("configuration") or {}).get("full_name", ""),
                    status=(r.get("status") or {}).get("abbrev", ""),
                    net=pd.Timestamp(r["net"]).to_pydatetime(),
                    window_start=pd.Timestamp(r.get("window_start") or r["net"]).to_pydatetime(),
                    window_end=pd.Timestamp(r.get("window_end") or r["net"]).to_pydatetime(),
                    pad_lat=float(r["pad"]["latitude"]), pad_lon=float(r["pad"]["longitude"]),
                    location=r["pad"]["location"]["name"], orbit=orbit,
                )
            )  # fmt: skip
        except (KeyError, TypeError, ValueError):
            continue
    return out


def sun_sync_inclination(alt_km: float) -> float:
    a = RE + alt_km
    n = math.sqrt(MU / a**3)
    rate = 2 * math.pi / (365.2422 * 86400)  # rad/s eastward
    cos_i = -rate / (1.5 * n * J2 * (RE / a) ** 2)
    return math.degrees(math.acos(cos_i))


def target_orbit(lc: Launch) -> dict:
    name = f"{lc.name} {lc.mission}".upper()
    lat = abs(lc.pad_lat)
    west_coast = lc.pad_lon < -100 and lc.pad_lat > 30
    if any(w in name for w in ISS_WORDS) and lc.orbit in ("LEO", "N/A"):
        return {"kind": "LEO", "alt": 210.0, "inc": 51.64, "why": "ISS rendezvous"}
    if any(w in name for w in CSS_WORDS):
        return {"kind": "LEO", "alt": 210.0, "inc": 41.47, "why": "Tiangong rendezvous"}
    if "STARLINK" in name:
        inc = 53.0 if west_coast or lc.pad_lat < 27 else 43.0
        if west_coast and ("15-" in name):
            inc = 70.0
        if west_coast and ("17-" in name):
            inc = 97.6
        return {"kind": "LEO", "alt": 280.0, "inc": inc, "why": "Starlink insertion orbit (assumed)"}
    if lc.orbit == "SSO":
        return {
            "kind": "LEO",
            "alt": 550.0,
            "inc": sun_sync_inclination(550.0),
            "why": "sun-synchronous at 550 km (J2)",
        }
    if lc.orbit == "PO":
        return {"kind": "LEO", "alt": 550.0, "inc": 90.0, "why": "polar orbit"}
    if lc.orbit in ("GTO", "GEO", "GSO"):
        return {"kind": "GTO", "alt": 200.0, "inc": max(lat, 0.0), "apogee": 35786.0, "why": "geostationary transfer"}
    if lc.orbit == "MEO":
        return {"kind": "MEO", "alt": 20000.0, "inc": 56.0, "why": "navigation-type MEO"}
    if lc.orbit in ("LEO",):
        return {"kind": "LEO", "alt": 450.0, "inc": max(lat + 1.0, 45.0 if lat < 45 else lat), "why": "generic LEO"}
    return {"kind": "LEO", "alt": 200.0, "inc": max(lat, 28.5), "why": "parking orbit only (escape/unknown)"}


def launch_azimuth(lat_deg: float, inc_deg: float, southward: bool) -> tuple[float, float]:
    """Inertial launch azimuth (deg from north) and the reachable inclination."""
    lat = math.radians(lat_deg)
    inc = max(inc_deg, abs(lat_deg)) if inc_deg <= 90 else inc_deg
    s = math.cos(math.radians(inc)) / math.cos(lat)
    s = max(-1.0, min(1.0, s))
    beta = math.degrees(math.asin(s))
    return (180.0 - beta) % 360 if southward else beta % 360, inc


def _gmst(t: datetime) -> float:
    jd = (t - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400.0
    return math.radians((280.46061837 + 360.98564736629 * jd) % 360.0)


def insertion_state(lc: Launch, orbit: dict, liftoff: datetime) -> tuple[np.ndarray, float, dict]:
    west_coast = lc.pad_lon < -100 and lc.pad_lat > 30
    southward = orbit["inc"] > 90 or west_coast
    az, inc = launch_azimuth(lc.pad_lat, orbit["inc"], southward)
    phi, lam, b = math.radians(lc.pad_lat), math.radians(lc.pad_lon), math.radians(az)
    up = np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])
    east = np.array([-math.sin(lam), math.cos(lam), 0.0])
    north = np.cross(up, east)
    d0 = math.sin(b) * east + math.cos(b) * north
    theta = math.radians(20.0)  # downrange arc to insertion
    u1 = math.cos(theta) * up + math.sin(theta) * d0
    d1 = -math.sin(theta) * up + math.cos(theta) * d0
    t_ins = 720.0 if orbit["kind"] != "LEO" else 540.0
    g = _gmst(liftoff + timedelta(seconds=t_ins))
    rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    r = (RE + orbit["alt"]) * (rz @ u1)
    if orbit["kind"] == "GTO":
        a = RE + 0.5 * (orbit["alt"] + orbit["apogee"])
        v = math.sqrt(MU * (2 / np.linalg.norm(r) - 1 / a))
    else:
        v = math.sqrt(MU / np.linalg.norm(r))
    vel = v * (rz @ d1)
    return np.concatenate([r, vel]), t_ins, {"azimuth_deg": round(az, 2), "inclination_deg": round(inc, 2)}


def screen_launch(
    lc: Launch, sats: SatrecArray, cat_df: pd.DataFrame, step_s: float = 30.0, minute_step_s: float = 60.0,
    crewed_km: float = 200.0, active_km: float = 25.0, other_km: float = 5.0,
) -> dict:  # fmt: skip
    orbit = target_orbit(lc)
    ws, we = lc.window_start, lc.window_end
    if (we - ws).total_seconds() < 120:  # instantaneous window: show the effect of slipping +/- 20 min
        ws, we = lc.net - timedelta(minutes=20), lc.net + timedelta(minutes=20)
        instantaneous = True
    else:
        instantaneous = False
    # Screen the first orbit after insertion (GTO: up to apogee)
    duration = 5.5 * 3600.0 if orbit["kind"] != "LEO" else 2 * math.pi * math.sqrt((RE + orbit["alt"]) ** 3 / MU)
    state0, t_ins, geom = insertion_state(lc, orbit, ws)
    n_ref = int(duration // step_s) + 1
    t_ref = np.arange(n_ref) * step_s
    ref_full = propagate(state0, t_ref[-1], t_eval=t_ref).T  # (n_ref, 6) vehicle path for liftoff = ws
    ref, ref_v = ref_full[:, :3], ref_full[:, 3:]
    liftoffs = np.arange(0.0, (we - ws).total_seconds() + 1e-6, minute_step_s)
    # Absolute grid covering every candidate's flight
    t0 = ws + timedelta(seconds=t_ins)
    n_abs = int((liftoffs[-1] + duration) // step_s) + 2
    jd, fr = jd_fr_grid(t0, n_abs, step_s)
    norad = cat_df["NORAD_CAT_ID"].to_numpy()
    crewed_mask = np.isin(norad, list(CREWED))
    best = np.full(len(liftoffs), np.inf)
    best_crewed = np.full(len(liftoffs), np.inf)
    best_obj = np.full(len(liftoffs), -1)
    closed = np.zeros(len(liftoffs), dtype=bool)
    radius = active_km + 7.8 * step_s  # sample spacing slack: relative speed up to ~15.6 km/s over half a step
    crewed_list = np.flatnonzero(crewed_mask)
    standoff = np.where(cat_df["MANEUVERABLE"].to_numpy(), active_km, other_km)
    block = 40
    for k0 in range(0, n_abs, block):
        k1 = min(k0 + block, n_abs)
        err, r, v = sats.sgp4(jd[k0:k1], fr[k0:k1])
        for kk in range(k1 - k0):
            k = k0 + kk
            # which candidates are in flight at absolute step k, and where
            steps_since = k - liftoffs / step_s  # index into ref for each candidate
            active = (steps_since >= 0) & (steps_since < n_ref)
            if not active.any():
                continue
            ci = np.flatnonzero(active)
            idx = np.round(steps_since[ci]).astype(int).clip(0, n_ref - 1)
            ang = OMEGA_E * liftoffs[ci]
            c, s = np.cos(ang), np.sin(ang)

            def rot(x, c=c, s=s):

                return np.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1], x[:, 2]], axis=1)

            veh, veh_v = rot(ref[idx]), rot(ref_v[idx])
            pos, vel = r[:, kk, :], v[:, kk, :]
            ok = err[:, kk] == 0
            tree = cKDTree(np.where(ok[:, None], pos, 1e9))
            hits = tree.query_ball_point(veh, r=radius)
            for q, lst in enumerate(hits):
                if not lst:
                    continue
                lst_arr = np.asarray(lst)
                dr = pos[lst_arr] - veh[q]
                dv = vel[lst_arr] - veh_v[q]
                # closest approach within +/- half a step, assuming straight-line relative motion
                tstar = np.clip(-(dr * dv).sum(1) / np.maximum((dv * dv).sum(1), 1e-12), -step_s / 2, step_s / 2)
                d = np.linalg.norm(dr + dv * tstar[:, None], axis=1)
                cand = ci[q]
                j = int(np.argmin(d))
                if d[j] < best[cand]:
                    best[cand] = d[j]
                    best_obj[cand] = lst_arr[j]
                closed[cand] |= bool((d < standoff[lst_arr]).any())
            for cidx in crewed_list:  # crewed stations: larger stand-off, checked directly
                if not ok[cidx]:
                    continue
                dr = pos[cidx][None, :] - veh
                dv = vel[cidx][None, :] - veh_v
                tstar = np.clip(-(dr * dv).sum(1) / np.maximum((dv * dv).sum(1), 1e-12), -step_s / 2, step_s / 2)
                d = np.linalg.norm(dr + dv * tstar[:, None], axis=1)
                best_crewed[ci] = np.minimum(best_crewed[ci], d)
                closed[ci] |= d < crewed_km
    times = [ws + timedelta(seconds=float(x)) for x in liftoffs]
    intervals, cur = [], None
    for t, c in zip(times, closed, strict=True):
        if c and cur is None:
            cur = [t, t]
        elif c:
            cur[1] = t
        elif cur is not None:
            intervals.append(cur)
            cur = None
    if cur is not None:
        intervals.append(cur)
    names = cat_df["OBJECT_NAME"].to_numpy()
    return {
        "id": lc.id, "name": lc.name, "mission": lc.mission, "provider": lc.provider, "rocket": lc.rocket,
        "status": lc.status, "location": lc.location, "orbit_class": lc.orbit,
        "net": lc.net.isoformat(), "window_start": lc.window_start.isoformat(), "window_end": lc.window_end.isoformat(),
        "instantaneous": instantaneous, "assumed_orbit": {**orbit, **geom},
        "screened_minutes": len(liftoffs), "closed_minutes": int(closed.sum()),
        "closed_intervals": [[a.isoformat(), b.isoformat()] for a, b in intervals],
        "timeline": [
            {"t": t.isoformat(), "closed": bool(c), "min_km": round(float(b), 1) if np.isfinite(b) else None,
             "crewed_km": round(float(bc), 1) if np.isfinite(bc) else None,
             "closest": names[o] if o >= 0 else None}
            for t, c, b, bc, o in zip(times, closed, best, best_crewed, best_obj, strict=True)
        ],
        "radii_km": {"crewed": crewed_km, "active": active_km, "other": other_km},
    }  # fmt: skip


def upcoming(launches: list[Launch], now: datetime, days: float = 7.0) -> list[Launch]:
    end = now + timedelta(days=days)
    keep = [lc for lc in launches if now - timedelta(hours=1) <= lc.window_end and lc.net <= end]
    # Only precise schedules (a "Dec 31 00:00" placeholder is not a real window)
    return [lc for lc in keep if not (lc.net.hour == 0 and lc.net.minute == 0 and lc.status in ("TBD", "TBC"))]

"""Geomagnetic forecast used to widen drag-driven uncertainty.

Preferred source: Solarstorm's forecast API (project 2), configured with
KESSLER_SOLARSTORM_API_URL. Kessler expects

    GET {base}/forecast/kp  ->  {"issued": ISO-8601,
                                  "points": [{"time": ISO-8601, "kp": float}, ...],
                                  "f107": float (optional)}

(the parser also accepts "kp_pred"/"kp_forecast" keys and a bare list).
If the URL is unset or the call fails, Kessler reads the same upstream
products Solarstorm wraps directly from NOAA SWPC:
  * the 3-day Kp forecast (3-hourly, observed + predicted),
  * the 45-day Ap/F10.7 forecast (daily) to extend to the 7-day horizon.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd

from .timeutil import to_unix

log = logging.getLogger(__name__)

SWPC = "https://services.swpc.noaa.gov"
# Ap (daily) -> Kp equivalence (NOAA conversion table, interpolated in log Ap).
_AP = np.array(
    [0, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 22, 27, 32, 39, 48, 56, 67, 80, 94, 111, 132, 154, 179, 207, 236, 300, 400]
)  # noqa: E501
_KP = np.array(
    [
        0,
        0.33,
        0.67,
        1,
        1.33,
        1.67,
        2,
        2.33,
        2.67,
        3,
        3.33,
        3.67,
        4,
        4.33,
        4.67,
        5,
        5.33,
        5.67,
        6,
        6.33,
        6.67,
        7,
        7.33,
        7.67,
        8,
        8.33,
        8.67,
        9,
    ]
)  # noqa: E501


def ap_to_kp(ap: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(ap, dtype=float), _AP, _KP)


def g_scale(kp: float) -> int:
    """NOAA geomagnetic storm level: G1 at Kp 5 ... G5 at Kp 9."""
    return int(max(0, min(5, np.floor(kp + 1e-6) - 4)))


@dataclass
class SpaceWeather:
    source: str
    issued: datetime | None
    times: pd.DatetimeIndex  # start of each 3-hour slot
    kp: np.ndarray
    kind: list[str]  # observed / estimated / predicted / ap-derived
    f107: float = 90.0
    f107_81: float = 90.0
    notes: list[str] = field(default_factory=list)

    def kp_at(self, t: pd.DatetimeIndex | np.ndarray) -> np.ndarray:
        """Step-function lookup; beyond the data, hold the last value."""
        ts = to_unix(self.times)
        q = to_unix(t)
        idx = np.clip(np.searchsorted(ts, q, side="right") - 1, 0, len(ts) - 1)
        return self.kp[idx]

    def reference_kp(self, now: datetime) -> float:
        """Typical Kp over the 3 days before now - the conditions recent TLE
        drag terms were fitted under."""
        t = pd.Timestamp(now)
        sel = (self.times < t) & (self.times >= t - pd.Timedelta(days=3))
        return float(np.mean(self.kp[sel])) if sel.any() else 2.0

    def storms(self, now: datetime) -> list[dict]:
        out, cur = [], None
        for t, k in zip(self.times, self.kp, strict=True):
            if t < pd.Timestamp(now) - pd.Timedelta(hours=3):
                continue
            if k >= 5 - 1e-6:
                if cur is None:
                    cur = {"start": t, "end": t + pd.Timedelta(hours=3), "max_kp": k}
                else:
                    cur["end"] = t + pd.Timedelta(hours=3)
                    cur["max_kp"] = max(cur["max_kp"], k)
            elif cur is not None:
                out.append(cur)
                cur = None
        if cur is not None:
            out.append(cur)
        return [
            {"start": s["start"].isoformat(), "end": s["end"].isoformat(), "max_kp": round(float(s["max_kp"]), 2),
             "g_scale": g_scale(s["max_kp"])}
            for s in out
        ]  # fmt: skip

    def as_json(self, now: datetime) -> dict:
        return {
            "source": self.source,
            "issued": self.issued.isoformat() if self.issued else None,
            "f107": self.f107,
            "f107_81": self.f107_81,
            "reference_kp": round(self.reference_kp(now), 2),
            "series": [
                {"time": t.isoformat(), "kp": round(float(k), 2), "kind": kd}
                for t, k, kd in zip(self.times, self.kp, self.kind, strict=True)
            ],
            "storms": self.storms(now),
            "notes": self.notes,
        }


# ---- parsers -----------------------------------------------------------------


def parse_noaa_kp_forecast(data) -> pd.DataFrame:
    """noaa-planetary-k-index-forecast.json (list of dicts, or legacy list of lists)."""
    if data and isinstance(data[0], list):
        header, rows = data[0], data[1:]
        data = [dict(zip(header, r, strict=False)) for r in rows]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time_tag"], utc=True)
    df["kp"] = pd.to_numeric(df["kp"], errors="coerce")
    df["kind"] = df.get("observed", "predicted").fillna("predicted")
    return df.dropna(subset=["kp"])[["time", "kp", "kind"]]


def parse_noaa_45day(data: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["data"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    wide = df.pivot_table(index="time", columns="metric", values="value").reset_index()
    return wide  # columns: time, ap, f107


def parse_solarstorm(data) -> pd.DataFrame:
    points = data.get("points", data) if isinstance(data, dict) else data
    rows = []
    for p in points:
        kp = next((p[k] for k in ("kp", "kp_pred", "kp_forecast", "value") if k in p), None)
        t = p.get("time") or p.get("time_tag")
        if kp is not None and t:
            rows.append({"time": pd.Timestamp(t, tz="UTC") if "+" not in str(t) else pd.Timestamp(t), "kp": float(kp)})
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["kind"] = "predicted"
    return df


SOLARSTORM_PATHS = ("api/forecast.json", "api/v1/forecast.json", "forecast.json", "data/forecast.json", "forecast/kp")


def fetch_solarstorm(client: httpx.Client, base: str):
    """Try the paths Solarstorm may publish its Kp forecast at (static site or API)."""
    for path in SOLARSTORM_PATHS:
        try:
            resp = client.get(f"{base.rstrip('/')}/{path}")
            if resp.status_code != 200:
                continue
            data = resp.json()
            df = parse_solarstorm(data.get("kp", data) if isinstance(data, dict) and "points" not in data else data)
            if len(df):
                issued = data.get("issued") if isinstance(data, dict) else None
                return df, (pd.Timestamp(issued) if issued else None), path
        except Exception:
            continue
    return None


def build_space_weather(
    kp3: pd.DataFrame, d45: pd.DataFrame | None, now: datetime, horizon_days: float, source: str, issued=None
) -> SpaceWeather:
    """Merge 3-hourly Kp with daily Ap-derived Kp out to the horizon."""
    start = pd.Timestamp(now).floor("3h") - pd.Timedelta(days=3)
    end = pd.Timestamp(now) + pd.Timedelta(days=horizon_days + 1)
    grid = pd.date_range(start, end, freq="3h", tz="UTC")
    kp = pd.Series(np.nan, index=grid)
    kind = pd.Series("ap-derived", index=grid, dtype=object)
    k3 = kp3.set_index("time").sort_index()
    k3 = k3[~k3.index.duplicated(keep="last")]
    common = grid.intersection(k3.index)
    kp[common] = k3.loc[common, "kp"].to_numpy()
    kind[common] = k3.loc[common, "kind"].to_numpy()
    f107 = 90.0
    if d45 is not None and len(d45):
        d = d45.set_index("time").sort_index()
        day = grid.floor("D")
        apk = pd.Series(ap_to_kp(d["ap"].reindex(day, method="ffill").to_numpy()), index=grid)
        kp = kp.fillna(apk)
        if "f107" in d:
            f107 = float(d["f107"].iloc[: int(horizon_days) + 1].mean())
    kp = kp.ffill().bfill().fillna(2.0)
    return SpaceWeather(
        source=source, issued=issued, times=grid, kp=kp.to_numpy(), kind=list(kind), f107=f107, f107_81=f107
    )


def fetch_space_weather(
    now: datetime, horizon_days: float, solarstorm_url: str | None = None, client: httpx.Client | None = None
) -> SpaceWeather:
    own = client is None
    client = client or httpx.Client(timeout=30.0, headers={"User-Agent": "Kessler/1.0"})
    notes = []
    try:
        d45 = None
        try:
            d45 = parse_noaa_45day(client.get(f"{SWPC}/json/45-day-forecast.json").raise_for_status().json())
        except Exception as exc:  # optional extension beyond 3 days
            notes.append(f"45-day forecast unavailable: {exc}")
        kp_noaa = parse_noaa_kp_forecast(client.get(f"{SWPC}/products/noaa-planetary-k-index-forecast.json").json())
        if solarstorm_url:
            got = fetch_solarstorm(client, solarstorm_url)
            if got is not None:
                kp_ss, issued, path = got
                # Solarstorm's model covers the next hours; NOAA fills the rest of the 3 days.
                merged = pd.concat(
                    [kp_noaa[kp_noaa["time"] > kp_ss["time"].max()], kp_ss, kp_noaa[kp_noaa["kind"] == "observed"]]
                )
                merged = merged.drop_duplicates("time", keep="first")
                sw = build_space_weather(merged, d45, now, horizon_days, "solarstorm", issued)
                sw.notes = notes + [f"Solarstorm forecast from {path} for the first {len(kp_ss) * 3} h, NOAA after"]
                return sw
            notes.append("Solarstorm forecast not published yet; using NOAA SWPC directly")
        else:
            notes.append("Solarstorm API not configured; using NOAA SWPC directly")
        sw = build_space_weather(kp_noaa, d45, now, horizon_days, "noaa-swpc", datetime.now(UTC))
        sw.notes = notes
        return sw
    except Exception as exc:
        log.warning("space weather unavailable: %s", exc)
        grid = pd.date_range(pd.Timestamp(now).floor("3h") - pd.Timedelta(days=3), periods=int((horizon_days + 4) * 8),
                             freq="3h", tz="UTC")  # fmt: skip
        return SpaceWeather("none", None, grid, np.full(len(grid), 2.0), ["assumed"] * len(grid),
                            notes=notes + [f"no forecast: {exc}"])  # fmt: skip
    finally:
        if own:
            client.close()


def quiet(now: datetime, horizon_days: float = 7.0, kp: float = 2.0) -> SpaceWeather:
    grid = pd.date_range(pd.Timestamp(now).floor("3h") - pd.Timedelta(days=3), now + timedelta(days=horizon_days + 1),
                         freq="3h", tz="UTC")  # fmt: skip
    return SpaceWeather("constant", None, grid, np.full(len(grid), kp), ["assumed"] * len(grid))


# ---- observed history (for ML features over past windows) ----------------------


def parse_celestrak_sw(text: str) -> pd.DataFrame:
    """CelesTrak SW-Last5Years.csv -> 3-hourly observed Kp (+ daily F10.7).

    The file also holds forecast rows; only observed days (F10.7_DATA_TYPE
    starting with OBS) are kept. Kp is stored as tenths (3 = 0+, 7 = 1-).
    """
    import io

    df = pd.read_csv(io.StringIO(text))
    df = df[df["KP1"].notna() & df["F10.7_DATA_TYPE"].astype(str).str.startswith("OBS")]
    kp = df[[f"KP{k}" for k in range(1, 9)]].to_numpy(dtype=float) / 10.0
    days = pd.to_datetime(df["DATE"]).to_numpy(dtype="datetime64[ns]")
    times = (days[:, None] + (np.arange(8) * np.timedelta64(3, "h"))[None, :]).ravel()
    f107 = np.repeat(df["F10.7_OBS"].to_numpy(dtype=float), 8)
    return pd.DataFrame({"time": pd.to_datetime(times, utc=True), "kp": kp.ravel(), "f107": f107})


class KpSeries:
    """3-hourly Kp over [past, future] with fast window means/maxima."""

    def __init__(self, times: pd.DatetimeIndex, kp: np.ndarray):
        tu = to_unix(times)
        order = np.argsort(tu)
        self.t = tu[order]
        self.kp = np.asarray(kp, dtype=float)[order]
        self.cum = np.concatenate([[0.0], np.cumsum(self.kp)])

    @classmethod
    def combine(cls, observed: pd.DataFrame | None, sw: SpaceWeather) -> KpSeries:
        parts = []
        if observed is not None and len(observed):
            parts.append(observed[["time", "kp"]])
        parts.append(pd.DataFrame({"time": sw.times, "kp": sw.kp}))
        df = pd.concat(parts).drop_duplicates("time", keep="last").sort_values("time")
        return cls(pd.DatetimeIndex(df["time"]), df["kp"].to_numpy())

    def _idx(self, t_unix: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.t, t_unix, side="right") - 1, 0, len(self.t) - 1)

    def mean_between(self, ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
        ia = self._idx(np.minimum(ta, tb))
        ib = self._idx(np.maximum(ta, tb))
        return (self.cum[ib + 1] - self.cum[ia]) / (ib - ia + 1)

    def max_between(self, ta: np.ndarray, tb: np.ndarray, step: int = 8) -> np.ndarray:
        ia = self._idx(np.minimum(ta, tb))
        ib = self._idx(np.maximum(ta, tb))
        out = np.empty(len(ia))
        for k in range(len(ia)):
            out[k] = self.kp[ia[k] : ib[k] + 1].max()
        return out

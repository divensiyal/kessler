"""Screening one time chunk (one queue job) and merging chunk results."""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sgp4.api import SatrecArray

from .ephemeris import propagate_grid
from .kernel import refine_kernel, screen_kernel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkJob:
    """One unit of work: screen the whole catalog over [start, start + hours)."""

    index: int
    start: datetime
    hours: float
    coarse_step_s: float = 60.0
    fine_substeps: int = 6
    screen_km: float = 10.0
    max_rel_speed_km_s: float = 15.6

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["start"] = self.start.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ChunkJob:
        d = dict(d)
        d["start"] = datetime.fromisoformat(d["start"])
        return cls(**d)


def make_jobs(start: datetime, horizon_days: float, chunk_hours: float, **kw) -> list[ChunkJob]:
    n = int(np.ceil(horizon_days * 24 / chunk_hours))
    return [ChunkJob(i, start + timedelta(hours=i * chunk_hours), chunk_hours, **kw) for i in range(n)]


RESULT_FIELDS = ("i", "j", "tca_unix", "miss_km", "rel_speed_km_s", "state")


def screen_chunk(sats: SatrecArray, job: ChunkJob) -> dict[str, np.ndarray]:
    """Propagate every object over the chunk and return refined encounters."""
    t_start = time.perf_counter()
    n_int = int(round(job.hours * 3600 / job.coarse_step_s))
    # Two extra samples so refinement can step just past the chunk's end.
    eph = propagate_grid(sats, job.start, n_int + 2, job.coarse_step_s)
    t_prop = time.perf_counter() - t_start
    cap = max(50_000, 4 * eph.r.shape[1])
    while True:
        oi = np.empty(cap, dtype=np.int64)
        oj = np.empty(cap, dtype=np.int64)
        ok = np.empty(cap, dtype=np.int64)
        ot = np.empty(cap)
        count, overflow = screen_kernel(
            eph.r, eph.v, eph.valid, n_int, job.coarse_step_s, job.fine_substeps, job.screen_km,
            job.max_rel_speed_km_s, oi, oj, ok, ot,
        )  # fmt: skip
        if not overflow:
            break
        cap = int(count * 1.3) + 1000
    t_screen = time.perf_counter() - t_start - t_prop
    oi, oj, ok, ot = oi[:count], oj[:count], ok[:count], ot[:count]
    rk = np.empty(count, dtype=np.int64)
    rt = np.empty(count)
    miss = np.empty(count)
    state = np.empty((count, 12))
    refine_kernel(eph.r, eph.v, job.coarse_step_s, oi, oj, ok, ot, rk, rt, miss, state)
    tca = job.start.timestamp() + (rk + rt) * job.coarse_step_s
    rel = np.linalg.norm(state[:, 9:12] - state[:, 3:6], axis=1)
    # Keep encounters whose refined TCA lies inside this chunk; the next
    # chunk owns the rest (avoids double counting at the boundary).
    t_end = job.start.timestamp() + job.hours * 3600
    keep = (tca >= job.start.timestamp() - 0.5 * job.coarse_step_s / job.fine_substeps) & (tca < t_end)
    keep &= miss <= job.screen_km
    out = {
        "i": oi[keep].astype(np.int32),
        "j": oj[keep].astype(np.int32),
        "tca_unix": tca[keep],
        "miss_km": miss[keep],
        "rel_speed_km_s": rel[keep],
        "state": state[keep],
        "stats": np.array(
            [time.perf_counter() - t_start, t_prop, t_screen, count, int(keep.sum()), int(eph.valid.sum())]
        ),
    }
    return out


def result_to_bytes(res: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **res)
    return buf.getvalue()


def result_from_bytes(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}


def merge_results(results: list[dict[str, np.ndarray]], dedupe_s: float = 30.0) -> pd.DataFrame:
    """Concatenate chunk outputs, drop duplicate detections of one encounter."""
    parts = [r for r in results if len(r["i"])]
    if not parts:
        return pd.DataFrame(columns=["i", "j", "tca_unix", "miss_km", "rel_speed_km_s"])
    st = np.concatenate([r["state"] for r in parts])
    df = pd.DataFrame(
        {
            "i": np.concatenate([r["i"] for r in parts]),
            "j": np.concatenate([r["j"] for r in parts]),
            "tca_unix": np.concatenate([r["tca_unix"] for r in parts]),
            "miss_km": np.concatenate([r["miss_km"] for r in parts]),
            "rel_speed_km_s": np.concatenate([r["rel_speed_km_s"] for r in parts]),
        }
    )
    for n, col in enumerate(["r1x", "r1y", "r1z", "v1x", "v1y", "v1z", "r2x", "r2y", "r2z", "v2x", "v2y", "v2z"]):
        df[col] = st[:, n]
    df = df.sort_values(["i", "j", "tca_unix"]).reset_index(drop=True)
    same_pair = (df["i"].diff() == 0) & (df["j"].diff() == 0)
    new_group = ~(same_pair & (df["tca_unix"].diff() < dedupe_s))
    df["grp"] = new_group.cumsum()
    best = df.loc[df.groupby("grp")["miss_km"].idxmin()].drop(columns="grp")
    return best.sort_values("tca_unix").reset_index(drop=True)


def tca_datetime(unix: np.ndarray) -> pd.Series:
    return pd.to_datetime(unix, unit="s", utc=True)


def now_rounded(minutes: int = 10) -> datetime:
    t = datetime.now(UTC).replace(second=0, microsecond=0)
    return t - timedelta(minutes=t.minute % minutes)

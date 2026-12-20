"""Space-Track.org client (optional): full public catalog + TLE history.

CelesTrak publishes curated groups (~22,000 objects: all active satellites,
the big debris clouds, the GEO belt). Space-Track, the US Space Force's
distribution site, has every public object with a current element set
(~30,000+) and the historical element sets. A free account is needed;
set SPACETRACK_USER / SPACETRACK_PASSWORD as GitHub Actions secrets.

Usage guidelines followed: one login per run, the bulk `gp` query once a
day, `gp_history` only once to seed the archive, and stop on errors.
"""

from __future__ import annotations

import io
import logging

import httpx
import pandas as pd
from overhead.catalog import parse_gp_csv

log = logging.getLogger(__name__)
BASE = "https://www.space-track.org"
HISTORY_FIELDS = "NORAD_CAT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT"  # noqa: E501


class SpaceTrack:
    def __init__(self, user: str, password: str, timeout_s: float = 300.0):
        self.http = httpx.Client(base_url=BASE, timeout=timeout_s, headers={"User-Agent": "Kessler/1.0"})
        resp = self.http.post("/ajaxauth/login", data={"identity": user, "password": password})
        if resp.status_code != 200 or "Failed" in resp.text:
            raise RuntimeError(f"Space-Track login failed (HTTP {resp.status_code})")

    def close(self) -> None:
        try:
            self.http.get("/ajaxauth/logout")
        finally:
            self.http.close()

    def _csv(self, path: str) -> str:
        resp = self.http.get(path)
        resp.raise_for_status()
        return resp.text

    def full_catalog_gp(self) -> pd.DataFrame:
        """Newest element set of every on-orbit object with recent data."""
        text = self._csv("/basicspacedata/query/class/gp/decay_date/null-val/epoch/%3Enow-30/orderby/norad_cat_id/format/csv")
        return parse_gp_csv(text)

    def history(self, days: int = 14) -> pd.DataFrame:
        """All element sets from the last `days` days (used once to seed the archive)."""
        text = self._csv(
            f"/basicspacedata/query/class/gp_history/EPOCH/%3Enow-{days}/orderby/NORAD_CAT_ID,EPOCH/"
            f"predicates/{HISTORY_FIELDS}/format/csv"
        )
        df = pd.read_csv(io.StringIO(text))
        df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True, format="ISO8601")
        return df

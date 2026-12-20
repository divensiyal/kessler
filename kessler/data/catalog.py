"""The object catalog Kessler screens: orbital elements + physical metadata.

Data flows in from Overhead's catalog toolkit (project 1):
  * GP element sets (CelesTrak groups, or Space-Track's full catalog when
    credentials are configured), parsed by `overhead.catalog.parse_gp_csv`
    and merged with `merge_gp_sources` (newest element set per object);
  * SATCAT metadata (object type, owner, radar cross-section), enriched by
    `overhead.catalog.enrich_satcat` (category, operator, size bin).

On top of that Kessler adds what collision assessment needs: perigee and
apogee radii, a hard-body radius (HBR) per object, whether the object can
manoeuvre, and which constellation it belongs to.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from overhead.catalog import (
    DEFAULT_GP_SOURCES,
    CelesTrakClient,
    CelesTrakError,
    DataSource,
    GPSource,
    LocalDirSource,
    enrich_satcat,
    merge_gp_sources,
    parse_gp_csv,
    parse_satcat_csv,
)
from overhead.orbits import OrbitalElements, to_satrec
from sgp4.api import SatrecArray

log = logging.getLogger(__name__)

MU = 398600.4418  # km^3/s^2
RE = 6378.137  # km

# Overhead's default sets plus the analyst objects (tracked, not yet in the
# official catalog) - conjunction screening must include those too.
GP_SOURCES: tuple[GPSource, ...] = (*DEFAULT_GP_SOURCES, GPSource("analyst", group="analyst"))

# Known large structures get a measured radius instead of the RCS estimate.
HBR_OVERRIDES_M = {
    25544: 55.0,  # ISS (about 109 m across the trusses)
    48274: 30.0,  # Tiangong core module with docked modules
}

CONSTELLATION_PREFIXES = {
    "STARLINK": "Starlink",
    "ONEWEB": "OneWeb",
    "KUIPER": "Amazon Leo",
    "AMAZON LEO": "Amazon Leo",
    "QIANFAN": "Qianfan",
    "GUOWANG": "Guowang",
    "IRIDIUM": "Iridium",
    "GLOBALSTAR": "Globalstar",
    "ORBCOMM": "Orbcomm",
    "FLOCK": "Planet",
    "LEMUR": "Spire",
    "TRANSPORTER": "SDA",
}

CATALOG_COLUMNS = [
    "NORAD_CAT_ID", "OBJECT_NAME", "OBJECT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
    "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT",
]  # fmt: skip


def semi_major_axis_km(mean_motion_rev_day: np.ndarray) -> np.ndarray:
    n = np.asarray(mean_motion_rev_day, dtype=float) * 2 * math.pi / 86400.0
    return np.cbrt(MU / np.maximum(n, 1e-12) ** 2)


def estimate_hbr_m(object_type: pd.Series, rcs_m2: pd.Series, norad: pd.Series) -> np.ndarray:
    """Hard-body radius: radius of a sphere that encloses the object.

    The only public size information is the radar cross-section (RCS). The
    radius of a disc with that area, sqrt(RCS/pi), underestimates objects
    with solar arrays, so it is scaled up and clipped to type-dependent
    ranges (debris centimetres to a metre, rocket bodies a few metres).
    """
    rcs = pd.to_numeric(rcs_m2, errors="coerce").to_numpy(dtype=float)
    otype = object_type.fillna("UNK").to_numpy()
    base = np.where(np.isfinite(rcs) & (rcs > 0), 1.5 * np.sqrt(np.where(rcs > 0, rcs, 1.0) / math.pi), np.nan)
    defaults = {"PAY": 2.0, "R/B": 3.0, "DEB": 0.3, "UNK": 0.5, "TBA": 0.5}
    lo = {"PAY": 0.5, "R/B": 1.0, "DEB": 0.05, "UNK": 0.05, "TBA": 0.05}
    hi = {"PAY": 10.0, "R/B": 6.0, "DEB": 1.5, "UNK": 3.0, "TBA": 3.0}
    out = np.empty(len(otype))
    for k, t in enumerate(otype):
        t = t if t in defaults else "UNK"
        v = base[k] if np.isfinite(base[k]) else defaults[t]
        out[k] = min(max(v, lo[t]), hi[t])
    ids = norad.to_numpy()
    for nid, r in HBR_OVERRIDES_M.items():
        out[ids == nid] = r
    return out


def constellation_of(names: pd.Series) -> pd.Series:
    up = names.fillna("").str.upper()
    out = pd.Series(None, index=names.index, dtype=object)
    for prefix, label in CONSTELLATION_PREFIXES.items():
        out[up.str.startswith(prefix) & out.isna()] = label
    return out


@dataclass
class Catalog:
    """One row per object, sorted by NORAD id. Index = position in all arrays."""

    df: pd.DataFrame

    def __len__(self) -> int:
        return len(self.df)

    @property
    def norad(self) -> np.ndarray:
        return self.df["NORAD_CAT_ID"].to_numpy()

    def elements(self) -> list[OrbitalElements]:
        rows = self.df[CATALOG_COLUMNS].to_dict("records")
        for r in rows:
            r["EPOCH"] = r["EPOCH"].to_pydatetime()
        return [OrbitalElements.from_omm(r) for r in rows]

    def satrec_list(self) -> list:
        return [to_satrec(e) for e in self.elements()]

    def satrec_array(self) -> SatrecArray:
        return SatrecArray(self.satrec_list())

    def save(self, path: str | Path) -> None:
        self.df.to_parquet(path, index=False)

    @classmethod
    def load(cls, path: str | Path) -> Catalog:
        return cls(pd.read_parquet(path))

    def to_bytes(self) -> bytes:
        import io

        buf = io.BytesIO()
        self.df.to_parquet(buf, index=False)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> Catalog:
        import io

        return cls(pd.read_parquet(io.BytesIO(data)))


def build_catalog(
    gp: pd.DataFrame, satcat: pd.DataFrame | None, max_epoch_age_days: float = 30.0, now: pd.Timestamp | None = None
) -> Catalog:
    """Join GP elements with SATCAT metadata and derive screening fields."""
    df = gp.copy()
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    age = (now - df["EPOCH"]).dt.total_seconds() / 86400.0
    df = df[(age <= max_epoch_age_days) & (df["MEAN_MOTION"] > 0.05) & (df["ECCENTRICITY"] < 0.999)]
    if satcat is not None and len(satcat):
        meta = enrich_satcat(satcat)
        meta = meta[meta["DECAY_DATE"].isna()]
        keep = ["NORAD_CAT_ID", "OBJECT_TYPE", "OPS_STATUS_CODE", "OWNER", "RCS", "SIZE_BIN", "CATEGORY", "OPERATOR"]
        df = df.merge(meta[keep], on="NORAD_CAT_ID", how="left")
    else:
        for c in ("OBJECT_TYPE", "OPS_STATUS_CODE", "OWNER", "SIZE_BIN", "CATEGORY", "OPERATOR"):
            df[c] = None
        df["RCS"] = np.nan
    df["OBJECT_TYPE"] = df["OBJECT_TYPE"].fillna("UNK")
    df["CATEGORY"] = df["CATEGORY"].fillna("Unknown")
    a = semi_major_axis_km(df["MEAN_MOTION"].to_numpy())
    e = df["ECCENTRICITY"].to_numpy()
    df["A_KM"] = a
    df["PERIGEE_KM"] = a * (1 - e) - RE  # altitudes
    df["APOGEE_KM"] = a * (1 + e) - RE
    df = df[df["PERIGEE_KM"] > 80.0]  # already re-entering
    df["HBR_M"] = estimate_hbr_m(df["OBJECT_TYPE"], df["RCS"], df["NORAD_CAT_ID"])
    df["CONSTELLATION"] = constellation_of(df["OBJECT_NAME"])
    df["MANEUVERABLE"] = df["CATEGORY"].eq("Working satellite")
    df["EPOCH_AGE_D"] = ((now - df["EPOCH"]).dt.total_seconds() / 86400.0).round(3)
    df = df.sort_values("NORAD_CAT_ID").reset_index(drop=True)
    return Catalog(df)


# ---- fetching -------------------------------------------------------------


def fetch_celestrak_gp(source: DataSource, sources=GP_SOURCES) -> pd.DataFrame:
    frames = {}
    for s in sources:
        try:
            frames[s.key] = parse_gp_csv(source.gp_csv(s))
        except CelesTrakError as exc:
            if s.required:
                raise
            log.warning("skipping GP set %s: %s", s.key, exc)
    return merge_gp_sources(frames)


def load_catalog(
    source: DataSource | None = None,
    spacetrack=None,
    fixtures_dir: str | Path | None = None,
    celestrak_base_url: str = "https://celestrak.org",
    user_agent: str = "Kessler/1.0",
    now: pd.Timestamp | None = None,
) -> tuple[Catalog, dict]:
    """Fetch GP + SATCAT and build the catalog. Returns (catalog, info)."""
    info: dict = {}
    if fixtures_dir is not None:
        source = LocalDirSource(fixtures_dir)
    client = None
    if source is None:
        client = CelesTrakClient(base_url=celestrak_base_url, user_agent=user_agent)
        source = client
    try:
        if spacetrack is not None:
            gp = spacetrack.full_catalog_gp()
            info["gp_source"] = "space-track full catalog"
        else:
            gp = fetch_celestrak_gp(source)
            info["gp_source"] = "celestrak groups"
        satcat = parse_satcat_csv(source.satcat_csv())
    finally:
        if client is not None:
            client.close()
    cat = build_catalog(gp, satcat, now=now)
    on_orbit = int((satcat["DECAY_DATE"].isna() & (satcat["ORBIT_TYPE"].fillna("ORB") == "ORB")).sum())
    info.update(objects=len(cat), satcat_on_orbit=on_orbit, coverage=round(len(cat) / max(on_orbit, 1), 3))
    return cat, info

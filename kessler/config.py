"""Runtime settings, read from environment variables (prefix KESSLER_)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KESSLER_", env_file=".env", extra="ignore")

    # --- screening -----------------------------------------------------
    horizon_days: float = 7.0  # how far ahead to look
    chunk_hours: float = 6.0  # one queue job = this much time for the whole catalog
    coarse_step_s: float = 60.0  # SGP4 sample spacing (Hermite-interpolated in between)
    fine_substeps: int = 6  # fine step = coarse_step_s / fine_substeps = 10 s
    screen_km: float = 10.0  # report every approach closer than this
    max_rel_speed_km_s: float = 15.6  # upper bound for two Earth-orbiting objects (head-on LEO)

    # --- risk ----------------------------------------------------------
    pc_red: float = 1e-4  # action threshold used by most operators
    pc_yellow: float = 1e-6
    pc_target_after_maneuver: float = 1e-6
    export_top: int = 2000  # conjunctions written to the website
    detail_events: int = 150  # events with full 3D/timeline detail files
    plan_events: int = 40  # events that get an avoidance plan

    # --- data sources ----------------------------------------------------
    celestrak_base_url: str = "https://celestrak.org"
    user_agent: str = "Kessler/1.0 (+https://github.com/divensiyal/kessler)"
    spacetrack_user: str | None = None  # full catalog + TLE history when set
    spacetrack_password: str | None = None
    # Solarstorm (project 2) publishes its forecast on its GitHub Pages site; NOAA is the fallback.
    solarstorm_api_url: str | None = "https://divensiyal.github.io/solarstorm"
    ll2_base_url: str = "https://ll.thespacedevs.com/2.3.0"

    # --- infrastructure -------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    workers: int = 4
    executor: str = "redis"  # redis | local | modal
    history_days: int = 21  # TLE history kept for uncertainty/ML


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

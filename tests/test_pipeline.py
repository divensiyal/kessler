"""End-to-end smoke test: the daily and watch runs on captured fixtures."""

import json

import pandas as pd
import pytest
from conftest import FIX, FIXTURE_NOW

from kessler.pipeline.run import main


def test_daily_then_watch(tmp_path, fixtures_dir, monkeypatch):
    fx = tmp_path / "fx"
    (fx / "gp").mkdir(parents=True)
    for f in (fixtures_dir / "gp").glob("*.csv"):
        (fx / "gp" / f.name).write_text(f.read_text())
    (fx / "satcat.csv").write_text((fixtures_dir / "satcat.csv").read_text())
    for sub, src, dst in [
        ("swpc", "noaa-planetary-k-index-forecast.json", None),
        ("swpc", "45-day-forecast.json", None),
        ("spacedata", "SW-recent.csv", "SW-Last5Years.csv"),
        ("ll2", "ll2_upcoming.json", "upcoming.json"),
        ("socrates", "socrates_sample.csv", "sort-minRange.csv"),
    ]:
        (fx / sub).mkdir(exist_ok=True)
        (fx / sub / (dst or src)).write_text((fixtures_dir / src).read_text())
    monkeypatch.setenv("KESSLER_PLAN_EVENTS", "3")
    from kessler.config import get_settings

    get_settings.cache_clear()
    out, state = tmp_path / "site", tmp_path / "state"
    args = [
        "--state",
        str(state),
        "--out",
        str(out),
        "--fixtures",
        str(fx),
        "--executor",
        "local",
        "--now",
        "2026-12-20T00:00:00+00:00",
        "--horizon-days",
        "0.25",
    ]
    assert main(["daily", *args]) == 0
    status = json.loads((out / "status.json").read_text())
    assert status["ok"] and [s["name"] for s in status["stages"]][-1] == "export"
    conj = json.loads((out / "conjunctions.json").read_text())
    assert len(conj["events"]) > 0
    assert (out / "objects.bin").stat().st_size == 12 * 4 * json.loads((out / "objects.json").read_text())["count"]
    assert main(["watch", "--state", str(state), "--out", str(out), "--fixtures", str(fx)]) == 0
    runs = json.loads((out / "runs.json").read_text())
    assert [r["kind"] for r in runs] == ["daily", "watch"]
    get_settings.cache_clear()


def test_celestrak_not_updated_reuses_cached_download(tmp_path, monkeypatch):
    """CelesTrak answers 403 'has not updated' when asked twice within one 2-hour cycle:
    reuse the previous download, and let a watch run finish as 'no new data'."""
    from datetime import UTC, datetime, timedelta

    from overhead.catalog import CelesTrakError

    from kessler.config import Settings
    from kessler.data.catalog import load_catalog
    from kessler.log import RunMetrics
    from kessler.pipeline import run

    state = run.State(tmp_path / "state")
    cat, info = load_catalog(fixtures_dir=FIX, now=FIXTURE_NOW)
    cat.save(state.p("catalog.parquet"))
    fetched = datetime.now(UTC) - timedelta(minutes=130)
    state.p("catalog_meta.json").write_text(json.dumps({"fetched": fetched.isoformat(), "info": info}))

    def refuse(**kw):
        raise CelesTrakError(
            "CelesTrak answered HTTP 403 for https://celestrak.org/NORAD/elements/gp.php?GROUP=active: "
            "'GP data has not updated since your last successful download'",
            403,
        )

    monkeypatch.setattr(run, "load_catalog", refuse)
    settings = Settings(spacetrack_user="", spacetrack_password="")
    m = RunMetrics("watch", "t")
    got, _, when = run.fetch_catalog(settings, state, m, None, reuse_min=100)
    assert len(got) == len(cat) and m.info["catalog_reused_because"] == "celestrak unchanged"
    assert abs((when - pd.Timestamp(fetched)).total_seconds()) < 1

    out = tmp_path / "out"
    rc = run.main(["watch", "--state", str(state.root), "--out", str(out)])
    assert rc == 0
    status = json.loads((out / "status.json").read_text())
    assert status["ok"] and status["info"]["skipped"]

    def forbidden(**kw):
        raise CelesTrakError("CelesTrak answered HTTP 403: 'Forbidden'", 403)

    monkeypatch.setattr(run, "load_catalog", forbidden)
    state.p("catalog_meta.json").write_text(
        json.dumps({"fetched": (datetime.now(UTC) - timedelta(hours=5)).isoformat(), "info": info})
    )
    with pytest.raises(CelesTrakError):
        run.fetch_catalog(settings, state, RunMetrics("watch", "u"), None, reuse_min=100)

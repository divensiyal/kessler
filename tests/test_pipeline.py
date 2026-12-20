"""End-to-end smoke test: the daily and watch runs on captured fixtures."""

import json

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

"""Kessler pipeline entry point.

    python -m kessler.pipeline.run daily  --state state --out site/data
    python -m kessler.pipeline.run watch  --state state --out site/data
    python -m kessler.pipeline.run worker --run-id <id>        (started by the redis executor)

daily (once a day, ~10-20 min on a free GitHub runner):
  fetch -> history -> manoeuvres -> space weather -> uncertainty fit -> ML
  -> screening (queue/workers or Modal) -> assessment -> avoidance plans
  -> launch screening -> SOCRATES validation -> export
watch (every 2 hours, ~2 min): fetch new element sets, detect manoeuvres,
  refresh the globe's elements, export.
State that must survive between runs (TLE history, fitted models, run log)
lives in --state; the workflow syncs it with a GitHub Release.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from overhead.catalog import CelesTrakError
from sgp4.api import SatrecArray

from ..assess import STATE_COLS, assess, covariance_teme
from ..config import Settings, get_settings
from ..data.catalog import Catalog, load_catalog
from ..data.history import append_history, load_history, save_history
from ..log import RunMetrics, setup_logging
from ..maneuvers.detect import detect_maneuvers
from ..ml.model import Corrector, train_error_model
from ..screening.engine import make_jobs, merge_results, now_rounded
from ..spaceweather import KpSeries, fetch_space_weather, parse_celestrak_sw
from ..uncertainty.model import UncertaintyModel
from ..uncertainty.residuals import compute_residuals
from ..uncertainty.storm import StormWidener
from . import export as ex

log = logging.getLogger("kessler.pipeline")


class State:
    """Files persisted between runs."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def p(self, name: str) -> Path:
        return self.root / name

    def runs(self) -> list[dict]:
        f = self.p("runs.json")
        return json.loads(f.read_text()) if f.exists() else []

    def add_run(self, rec: dict, keep: int = 120) -> list[dict]:
        runs = (self.runs() + [rec])[-keep:]
        self.p("runs.json").write_text(json.dumps(runs, default=str))
        return runs

    def maneuver_log(self) -> pd.DataFrame:
        f = self.p("maneuvers.parquet")
        return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def not_updated(exc: Exception) -> bool:
    """CelesTrak's polite refusal: HTTP 403 'GP data has not updated since your last
    successful download'. Overhead's client stops querying after it, so the whole
    previous download is reused."""
    return getattr(exc, "status", None) == 403 and "has not updated" in str(exc)


def fetch_catalog(settings: Settings, state: State, metrics: RunMetrics, fixtures: str | None, reuse_min: float):
    """Latest catalog; reuses the previous run's download if it is fresh (CelesTrak asks
    for one download per 2-hour update) or if CelesTrak says nothing has changed.
    Sets metrics.info["catalog_reused_minutes"] whenever the cached download is used."""
    cached = state.p("catalog.parquet")
    meta_f = state.p("catalog_meta.json")
    meta = json.loads(meta_f.read_text()) if fixtures is None and cached.exists() and meta_f.exists() else None

    def reuse(reason: str):
        age = (datetime.now(UTC) - datetime.fromisoformat(meta["fetched"])).total_seconds() / 60
        metrics.info.update(catalog_reused_minutes=round(age, 1), catalog_reused_because=reason)
        return Catalog.load(cached), meta["info"], pd.Timestamp(meta["fetched"])

    if meta is not None:
        age = (datetime.now(UTC) - datetime.fromisoformat(meta["fetched"])).total_seconds() / 60
        if age < reuse_min:
            return reuse("fresh")
    st = None
    if settings.spacetrack_user and settings.spacetrack_password and fixtures is None:
        from ..data.spacetrack import SpaceTrack

        try:
            st = SpaceTrack(settings.spacetrack_user, settings.spacetrack_password)
        except Exception as exc:
            log.warning("Space-Track unavailable, using CelesTrak: %s", exc)
    try:
        try:
            cat, info = load_catalog(
                spacetrack=st, fixtures_dir=fixtures, celestrak_base_url=settings.celestrak_base_url,
                user_agent=settings.user_agent,
            )  # fmt: skip
        except CelesTrakError as exc:
            if meta is None or not not_updated(exc):
                raise
            log.info("CelesTrak has no new element sets since the last download; reusing it")
            return reuse("celestrak unchanged")
        if st is not None and not state.p("history.parquet").exists():
            try:  # seed the TLE archive once
                seed = st.history(14)
                seed["FETCHED"] = pd.Timestamp.now(tz="UTC")
                save_history(seed, state.p("history.parquet"))
                info["history_seeded_rows"] = len(seed)
            except Exception as exc:
                log.warning("history seed failed: %s", exc)
    finally:
        if st is not None:
            st.close()
    fetched = pd.Timestamp.now(tz="UTC")
    cat.save(cached)
    meta_f.write_text(json.dumps({"fetched": fetched.isoformat(), "info": info}))
    return cat, info, fetched


def update_history(cat: Catalog, state: State, fetched, settings: Settings, metrics: RunMetrics, rec):
    before = load_history(state.p("history.parquet"))
    after, new = append_history(before, cat.df, fetched, keep_days=settings.history_days)
    save_history(after, state.p("history.parquet"))
    rec.counts.update(
        history_rows=len(after), new_sets=len(new), objects_with_history=int(after["NORAD_CAT_ID"].nunique())
    )
    return before, after, new


def run_maneuvers(new, before, cat, model, now, state: State, out: Path, rec) -> pd.DataFrame:
    det = detect_maneuvers(new, before, cat.df, model, pd.Timestamp(now))
    logdf = state.maneuver_log()
    if len(det):
        flagged = det[det["flagged"]]
        logdf = pd.concat([logdf, flagged], ignore_index=True) if len(logdf) else flagged
    if len(logdf):
        logdf["epoch_new"] = pd.to_datetime(logdf["epoch_new"], utc=True)
        logdf = logdf[logdf["epoch_new"] > pd.Timestamp(now) - pd.Timedelta(days=30)]
        logdf = logdf.drop_duplicates(["NORAD_CAT_ID", "epoch_new"]).sort_values("epoch_new")
        logdf.to_parquet(state.p("maneuvers.parquet"), index=False)
    rec.counts.update(checked=int(len(det)), flagged=int(det["flagged"].sum()) if len(det) else 0)
    keep = ["NORAD_CAT_ID", "OBJECT_NAME", "OBJECT_TYPE", "OPERATOR", "CONSTELLATION", "epoch_prev", "epoch_new",
            "detected_at", "latency_h", "dt_days", "mahalanobis", "da_km", "di_deg", "de", "dv_est_m_s", "kind",
            "method", "anomaly_score", "routine", "maneuverable", "altitude_km", "dR", "dT", "dN"]  # fmt: skip
    recent = logdf[[c for c in keep if c in logdf.columns]].tail(400) if len(logdf) else pd.DataFrame()
    stats = {
        "checked_this_run": int(len(det)),
        "flagged_this_run": rec.counts["flagged"],
        "flagged_30d": int(len(logdf)),
        "by_kind": logdf["kind"].value_counts().to_dict() if len(logdf) else {},
        "non_routine_30d": int((~logdf["routine"].astype(bool)).sum()) if len(logdf) else 0,
    }
    if len(det):
        stats["distribution"] = {
            "mahalanobis_p50": float(det["mahalanobis"].median()),
            "mahalanobis_p99": float(det["mahalanobis"].quantile(0.99)),
        }
    ex.write_json(out / "maneuvers.json", {"updated": now, "stats": stats, "events": recent.to_dict("records")[::-1]})
    return logdf


def kp_history(settings: Settings, fixtures: str | None) -> pd.DataFrame | None:
    try:
        if fixtures:
            return parse_celestrak_sw((Path(fixtures) / "spacedata" / "SW-Last5Years.csv").read_text())
        r = httpx.get(f"{settings.celestrak_base_url}/SpaceData/SW-Last5Years.csv", timeout=60,
                      headers={"User-Agent": settings.user_agent})  # fmt: skip
        r.raise_for_status()
        return parse_celestrak_sw(r.text)
    except Exception as exc:
        log.warning("observed Kp history unavailable: %s", exc)
        return None


def space_weather_from_fixtures(fx: Path, now: datetime, horizon_days: float):
    from ..spaceweather import build_space_weather, parse_noaa_45day, parse_noaa_kp_forecast

    kp3 = parse_noaa_kp_forecast(json.loads((fx / "swpc" / "noaa-planetary-k-index-forecast.json").read_text()))
    d45 = parse_noaa_45day(json.loads((fx / "swpc" / "45-day-forecast.json").read_text()))
    return build_space_weather(kp3, d45, now, horizon_days, "noaa-swpc (fixtures)")


def screen(cat: Catalog, now: datetime, settings: Settings, run_id: str, executor: str):
    from .. import executors

    kw = dict(coarse_step_s=settings.coarse_step_s, fine_substeps=settings.fine_substeps,
              screen_km=settings.screen_km, max_rel_speed_km_s=settings.max_rel_speed_km_s)  # fmt: skip
    jobs = make_jobs(now, settings.horizon_days, settings.chunk_hours, **kw)
    if executor == "modal":
        try:
            results, info = executors.run_modal(cat, jobs)
        except Exception as exc:
            log.warning("Modal failed (%s); falling back to Redis workers", exc)
            executor = "redis"
    if executor == "redis":
        try:
            results, info = executors.run_redis(cat, jobs, settings.redis_url, settings.workers, run_id)
        except Exception as exc:
            log.warning("Redis executor failed (%s); running in-process", exc)
            executor = "local"
    if executor == "local":
        results, info = executors.run_local(cat, jobs)
    stats = np.array([r["stats"] for r in results])
    info.update(jobs=len(jobs), candidates=int(stats[:, 3].sum()), propagate_s=round(float(stats[:, 1].sum()), 1),
                kernel_s=round(float(stats[:, 2].sum()), 1))  # fmt: skip
    return merge_results(results), info


def plan_events(assessed: pd.DataFrame, cat: Catalog, now: datetime, settings: Settings) -> dict:
    from ..avoidance.planner import plan_avoidance

    man = cat.df["MANEUVERABLE"].to_numpy()
    cand = assessed[~assessed["intra_fleet"] & ~assessed["colocated"] & assessed["maneuverable"] & ~assessed["slow"]]
    cand = cand[cand["pc"] >= settings.pc_yellow].sort_values("pc", ascending=False).head(settings.plan_events)
    plans = {}
    for r in cand.itertuples():
        st = np.array([getattr(r, c) for c in STATE_COLS])
        s1 = np.array([[r.sig1_R, r.sig1_T, r.sig1_N]])
        s2 = np.array([[r.sig2_R, r.sig2_T, r.sig2_N]])
        C = covariance_teme(s1, st[None, 0:3], st[None, 3:6])[0] + covariance_teme(s2, st[None, 6:9], st[None, 9:12])[0]
        who = 1 if man[r.i] else 2
        try:
            p = plan_avoidance(st[0:3], st[3:6], st[6:9], st[9:12], C, r.hbr_m / 1000.0, r.tca_unix,
                               now.timestamp(), maneuvering=who, target=settings.pc_target_after_maneuver)  # fmt: skip
            plans[ex.event_id(r)] = p.as_json()
        except Exception as exc:
            log.warning("plan failed for %s: %s", ex.event_id(r), exc)
    return plans


def screen_launches(cat: Catalog, sats, now: datetime, settings: Settings, fixtures: str | None, out: Path, rec):
    from ..launch.screen import parse_ll2, screen_launch, upcoming

    try:
        if fixtures:
            data = json.loads((Path(fixtures) / "ll2" / "upcoming.json").read_text())
        else:
            r = httpx.get(f"{settings.ll2_base_url}/launches/upcoming/", timeout=60,
                          params={"limit": 40, "mode": "normal", "hide_recent_previous": "true"},
                          headers={"User-Agent": settings.user_agent})  # fmt: skip
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        ex.write_json(out / "launches.json", {"updated": now, "error": str(exc), "launches": []})
        rec.counts.update(launches=0, error=str(exc)[:200])
        return
    lcs = upcoming(parse_ll2(data), now, settings.horizon_days)
    results = []
    for lc in lcs[:12]:
        try:
            results.append(screen_launch(lc, sats, cat.df))
        except Exception as exc:
            log.warning("launch screening failed for %s: %s", lc.name, exc)
    ex.write_json(
        out / "launches.json", {"updated": now, "source": "Launch Library 2 (The Space Devs)", "launches": results}
    )
    rec.counts.update(launches=len(results))


def validate(assessed, cat: Catalog, history, now: datetime, settings: Settings, fixtures, out: Path, rec):
    from ..validation.socrates import compare, parse_socrates, replay

    try:
        if fixtures:
            text = (Path(fixtures) / "socrates" / "sort-minRange.csv").read_text()
        else:
            r = httpx.get(f"{settings.celestrak_base_url}/SOCRATES/sort-minRange.csv", timeout=120,
                          headers={"User-Agent": settings.user_agent})  # fmt: skip
            r.raise_for_status()
            text = r.text
        soc = parse_socrates(text)
    except Exception as exc:
        ex.write_json(out / "validation.json", {"updated": now, "error": str(exc)})
        return
    t0 = now.timestamp()
    res = compare(assessed, soc, cat.df, t0, t0 + settings.horizon_days * 86400)
    res["replay"] = replay(soc[(soc["tca_unix"] >= t0)], history)
    res["updated"] = now
    res["socrates_rows"] = int(len(soc))
    ex.write_json(out / "validation.json", res)
    rec.counts.update(recall_same_tle=res.get("recall_same_tle"), recall_covered=res.get("recall_covered"),
                      replay_events=res["replay"].get("events"))  # fmt: skip


def write_status(out: Path, metrics: RunMetrics, runs: list[dict]) -> None:
    ex.write_json(out / "status.json", metrics.as_dict())
    ex.write_json(out / "runs.json", runs[-60:])


def daily(args, settings: Settings) -> int:
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    m = RunMetrics("daily", run_id)
    state, out = State(args.state), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = now_rounded(10) if not args.now else datetime.fromisoformat(args.now)
    m.info.update(now=now.isoformat(), horizon_days=settings.horizon_days, executor=args.executor)
    try:
        with m.stage("fetch") as rec:
            cat, info, fetched = fetch_catalog(settings, state, m, args.fixtures, reuse_min=100)
            rec.counts.update(**{k: v for k, v in info.items() if not isinstance(v, dict)})
            m.info["catalog"] = info
        with m.stage("history") as rec:
            before, history, new = update_history(cat, state, fetched, settings, m, rec)
        model = UncertaintyModel.load(state.p("uncertainty.json"))
        with m.stage("maneuvers") as rec:
            run_maneuvers(new, before, cat, model, now, state, out, rec)
        with m.stage("space_weather") as rec:
            if args.fixtures:
                sw = space_weather_from_fixtures(Path(args.fixtures), now, settings.horizon_days)
            else:
                sw = fetch_space_weather(now, settings.horizon_days, settings.solarstorm_api_url)
            kp = KpSeries.combine(kp_history(settings, args.fixtures), sw)
            ex.write_json(out / "spaceweather.json", sw.as_json(now))
            rec.counts.update(source=sw.source, storms=len(sw.storms(now)), reference_kp=round(sw.reference_kp(now), 2))
        with m.stage("uncertainty") as rec:
            residuals = compute_residuals(history)
            model = UncertaintyModel.fit(residuals, cat.df)
            model.save(state.p("uncertainty.json"))
            rec.counts.update(residual_pairs=len(residuals), fitted_classes=len(model.params),
                              objects_scaled=len(model.object_scale))  # fmt: skip
        with m.stage("ml") as rec:
            err_model = train_error_model(residuals, cat.df, kp)
            err_model.save(state.p("error_model.joblib"))
            rec.counts.update(status=err_model.metrics.get("status"), active=err_model.active,
                              improvement=err_model.metrics.get("improvement_median"))  # fmt: skip
        with m.stage("screening") as rec:
            enc, sinfo = screen(cat, now, settings, run_id, args.executor)
            rec.counts.update(encounters=len(enc), **{k: v for k, v in sinfo.items() if not isinstance(v, dict)})
            m.info["screening"] = sinfo
        with m.stage("assessment") as rec:
            storm = StormWidener(sw, now, cat.df)
            assessed = assess(enc, cat.df, model, storm, Corrector(err_model, cat.df, kp))
            rec.counts.update(
                red=int((assessed["risk"] == "red").sum()), yellow=int((assessed["risk"] == "yellow").sum())
            )
        with m.stage("avoidance") as rec:
            plans = plan_events(assessed, cat, now, settings)
            rec.counts.update(plans=len(plans))
        sat_list = cat.satrec_list()
        sats = SatrecArray(sat_list)
        with m.stage("launches") as rec:
            screen_launches(cat, sats, now, settings, args.fixtures, out, rec)
        with m.stage("validation") as rec:
            validate(assessed, cat, history, now, settings, args.fixtures, out, rec)
        with m.stage("export") as rec:
            export_daily(out, assessed, cat, sats, sat_list, plans, model, err_model, now, settings, rec)
    except Exception:
        log.error("daily run failed", exc_info=True)
        m.info["error"] = traceback.format_exc()[-3000:]
    m.finish()
    write_status(out, m, state.add_run(m.as_dict()))
    return 0 if m.ok else 1


def export_daily(out, assessed, cat, sats, sat_list, plans, model, err_model, now, settings, rec):
    sel = ex.select_for_export(assessed, settings.export_top)
    detail_rows = sel[~sel["intra_fleet"]].head(settings.detail_events)
    details = set()
    (out / "events").mkdir(parents=True, exist_ok=True)
    for old in (out / "events").glob("*.json"):
        old.unlink()
    for r in detail_rows.itertuples():
        pair = SatrecArray([sat_list[r.i], sat_list[r.j]])
        d = ex.event_detail(r, cat.df, pair, plans.get(ex.event_id(r)))
        ex.write_json(out / "events" / f"{d['id']}.json", d)
        details.add(d["id"])
    rows = ex.conjunction_rows(sel, cat.df, plans, details)
    ex.write_json(out / "conjunctions.json", {"generated": now, "horizon_days": settings.horizon_days,
                                              "screen_km": settings.screen_km, "events": rows})  # fmt: skip
    ex.write_json(out / "summary.json", {"generated": now, **ex.summary(assessed, cat.df)})
    n_csv = ex.full_csv(out / "conjunctions_full.csv.gz", assessed, cat.df)
    flags = np.zeros(len(cat), dtype=np.float32)
    flags[cat.df["MANEUVERABLE"].to_numpy()] += ex.FLAG_MANEUVERABLE
    risky = sel[sel["risk"] != "green"]
    idx = np.unique(np.concatenate([risky["i"], risky["j"]])) if len(risky) else np.array([], dtype=int)
    flags[idx] += ex.FLAG_RISKY
    red = sel[sel["risk"] == "red"]
    if len(red):
        flags[np.unique(np.concatenate([red["i"], red["j"]]))] += ex.FLAG_RED
    obj = ex.export_objects(out, cat.df, sats, now, flags)
    ex.write_json(out / "model.json", {"generated": now, "uncertainty": model.to_json() | {"object_scale": None},
                                       "error_model": err_model.metrics})  # fmt: skip
    ex.write_json(out / "manifest.json", {"generated": now, "kind": "daily", "objects": obj["objects"],
                                          "conjunctions": len(rows), "details": len(details)})  # fmt: skip
    rec.counts.update(exported=len(rows), details=len(details), csv_rows=n_csv)


def watch(args, settings: Settings) -> int:
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    m = RunMetrics("watch", run_id)
    state, out = State(args.state), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).replace(microsecond=0)
    m.info.update(now=now.isoformat())
    try:
        with m.stage("fetch") as rec:
            # CelesTrak publishes every 2 hours; a download younger than ~100 min has nothing new
            cat, info, fetched = fetch_catalog(settings, state, m, args.fixtures, reuse_min=100)
            rec.counts.update(objects=len(cat))
        if "catalog_reused_minutes" in m.info:
            m.info["skipped"] = "no new element sets since the last download"
            log.info("watch: nothing new to check")
            m.finish()
            write_status(out, m, state.add_run(m.as_dict()))
            return 0
        with m.stage("history") as rec:
            before, history, new = update_history(cat, state, fetched, settings, m, rec)
        model = UncertaintyModel.load(state.p("uncertainty.json"))
        with m.stage("maneuvers") as rec:
            logdf = run_maneuvers(new, before, cat, model, now, state, out, rec)
        with m.stage("export") as rec:
            sats = cat.satrec_array()
            flags = np.zeros(len(cat), dtype=np.float32)
            flags[cat.df["MANEUVERABLE"].to_numpy()] += ex.FLAG_MANEUVERABLE
            # keep the daily risk flags for objects still in the catalog
            prev = out / "objects.json"
            if prev.exists() and (out / "objects.bin").exists():
                pm = json.loads(prev.read_text())
                pf = np.frombuffer((out / "objects.bin").read_bytes(), dtype=np.float32).reshape(-1, pm["stride"])[
                    :, 10
                ]
                carry = pd.Series(pf.astype(int) & (ex.FLAG_RISKY | ex.FLAG_RED), index=pm["norad"])
                flags += carry.reindex(cat.df["NORAD_CAT_ID"]).fillna(0).to_numpy(dtype=np.float32)
            if len(logdf):
                recent = logdf[pd.to_datetime(logdf["epoch_new"], utc=True) > pd.Timestamp(now) - pd.Timedelta(days=2)]
                flags[np.isin(cat.df["NORAD_CAT_ID"], recent["NORAD_CAT_ID"])] += ex.FLAG_MANEUVERED
            obj = ex.export_objects(out, cat.df, sats, now, flags)
            rec.counts.update(**obj)
    except Exception:
        log.error("watch run failed", exc_info=True)
        m.info["error"] = traceback.format_exc()[-3000:]
    m.finish()
    write_status(out, m, state.add_run(m.as_dict()))
    return 0 if m.ok else 1


def main(argv=None) -> int:
    setup_logging()
    ap = argparse.ArgumentParser(prog="kessler")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("daily", "watch"):
        s = sub.add_parser(name)
        s.add_argument("--state", default="state")
        s.add_argument("--out", default="site/data")
        s.add_argument("--fixtures", default=None, help="read sources from a captured fixtures folder")
        s.add_argument("--executor", default=get_settings().executor, choices=["redis", "local", "modal"])
        s.add_argument("--run-id", default=None)
        s.add_argument("--now", default=None, help="override start time (ISO-8601)")
        s.add_argument("--horizon-days", type=float, default=None)
    w = sub.add_parser("worker")
    w.add_argument("--run-id", required=True)
    w.add_argument("--worker-id", default=None)
    args = ap.parse_args(argv)
    settings = get_settings()
    if args.cmd == "worker":
        from ..executors import worker_loop

        worker_loop(settings.redis_url, args.run_id, args.worker_id)
        return 0
    if args.horizon_days:
        settings = settings.model_copy(update={"horizon_days": args.horizon_days})
    return daily(args, settings) if args.cmd == "daily" else watch(args, settings)


if __name__ == "__main__":
    sys.exit(main())

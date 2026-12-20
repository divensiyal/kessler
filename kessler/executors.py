"""Where screening jobs run: in-process, on Redis workers, or on Modal.

All three call the same pure function, `screen_chunk(sats, job)`, so the
results are identical; only the place and the parallelism differ.

  local  - one process, jobs in sequence (tests, laptops)
  redis  - N worker processes pull jobs from a Redis queue (GitHub Actions
           runs Redis as a service container next to the job)
  modal  - Modal containers, one per job, fanned out with .map()
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import time
import traceback

import redis

from .data.catalog import Catalog
from .log import log_event, setup_logging
from .queue import JobQueue
from .screening.engine import ChunkJob, result_from_bytes, result_to_bytes, screen_chunk

log = logging.getLogger("kessler.executor")


def run_local(catalog: Catalog, jobs: list[ChunkJob]) -> tuple[list[dict], dict]:
    sats = catalog.satrec_array()
    out = []
    for job in jobs:
        out.append(screen_chunk(sats, job))
    return out, {"executor": "local", "workers": 1}


def worker_loop(redis_url: str, run_id: str, worker_id: str | None = None, idle_exit_s: float = 20.0) -> int:
    """Pull jobs until the queue stays empty for `idle_exit_s` seconds."""
    setup_logging()
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
    q = JobQueue(redis.Redis.from_url(redis_url), run_id)
    blob = None
    while blob is None:  # the producer uploads the catalog before enqueueing
        blob = q.get_blob("catalog")
        if blob is None:
            time.sleep(0.5)
    sats = Catalog.from_bytes(blob).satrec_array()
    log_event(log, "worker ready", worker=worker_id, objects=len(sats))
    stop_beat = q.start_heartbeat(worker_id)
    done, idle_since = 0, time.time()
    while True:
        job = q.claim(worker_id)
        if job is None:
            if time.time() - idle_since > idle_exit_s:
                break
            continue
        t0 = time.time()
        try:
            res = screen_chunk(sats, ChunkJob.from_dict(job.payload))
            q.complete(worker_id, job, result_to_bytes(res), time.time() - t0)
            done += 1
            log_event(log, "job done", worker=worker_id, job=job.id, chunk=job.payload["index"],
                      seconds=round(time.time() - t0, 2), encounters=int(len(res["i"])))  # fmt: skip
        except Exception as exc:
            q.fail(worker_id, job, traceback.format_exc())
            log.error("job failed: %s", exc, extra={"fields": {"worker": worker_id, "job": job.id}})
        idle_since = time.time()
    stop_beat.set()
    log_event(log, "worker exit", worker=worker_id, jobs=done)
    return done


def run_redis(catalog: Catalog, jobs: list[ChunkJob], redis_url: str, n_workers: int, run_id: str):
    client = redis.Redis.from_url(redis_url)
    client.ping()
    q = JobQueue(client, run_id)
    q.put_blob("catalog", catalog.to_bytes())
    env = {**os.environ, "NUMBA_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "kessler.pipeline.run", "worker", "--run-id", run_id, "--worker-id", f"w{k}"],
            env=env,
        )
        for k in range(n_workers)
    ]
    t0 = time.time()
    ids = q.enqueue([j.to_dict() for j in jobs])
    last = [-1]

    def progress(done, total):
        if done != last[0]:
            last[0] = done
            log_event(log, "queue progress", done=done, total=total, seconds=round(time.time() - t0, 1))

    try:
        raw = q.wait(ids, timeout_s=3 * 3600, on_progress=progress, alive=lambda: any(p.poll() is None for p in procs))
    finally:
        for p in procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        if any(p.returncode not in (0, None) for p in procs):
            log.warning("some workers exited with errors: %s", [p.returncode for p in procs])
    results = [result_from_bytes(raw[i]) for i in ids]
    m = q.metrics()
    q.cleanup()
    info = {
        "executor": "redis",
        "workers": n_workers,
        "wall_seconds": round(time.time() - t0, 1),
        "job_seconds_total": round(m.get("job_seconds", 0.0), 1),
        "retries": int(m.get("failed_attempts", 0)),
        "reaped": int(m.get("reaped", 0)),
        "duplicates_skipped": int(m.get("duplicates_skipped", 0)),
        "jobs_by_worker": {k.split(":", 1)[1]: int(v) for k, v in m.items() if k.startswith("done_by:")},
    }
    return results, info


def run_modal(catalog: Catalog, jobs: list[ChunkJob]):
    """Fan out on Modal (needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET)."""
    import modal

    t0 = time.time()
    fn = modal.Function.from_name("kessler", "screen_chunk_remote")
    blob = catalog.to_bytes()
    raw = list(fn.starmap([(blob, j.to_dict()) for j in jobs], order_outputs=True))
    return [result_from_bytes(b) for b in raw], {
        "executor": "modal",
        "workers": len(jobs),
        "wall_seconds": round(time.time() - t0, 1),
    }

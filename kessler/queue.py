"""A small reliable job queue on Redis (the "reliable queue" pattern).

Why not just multiprocessing? The queue decouples the producer from the
workers: workers can run on any machine that reaches Redis, can crash and
be replaced, and the producer only waits for results. The same screening
function also runs on Modal (see modal_app.py) for elastic fan-out.

Keys (prefix = "kessler:<run_id>"):
  :pending           LIST   job ids waiting
  :processing:<w>    LIST   job ids a worker has claimed (moved atomically)
  :job:<id>          HASH   payload, attempts, worker, started
  :result:<id>       STRING result bytes (compressed numpy arrays)
  :dead              LIST   job ids that failed max_attempts times
  :catalog           STRING catalog parquet bytes (workers need only Redis)
  :heartbeat:<w>     STRING worker liveness (expires)
  :metrics           HASH   counters for the System panel

Claim = BLMOVE pending -> processing:<w> (atomic, so a job is never lost:
if a worker dies, its processing list still holds the job and the
producer's reaper puts it back once the worker's heartbeat expires).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass

import redis


@dataclass
class Job:
    id: str
    payload: dict
    attempts: int


class JobQueue:
    def __init__(self, client: redis.Redis, run_id: str, max_attempts: int = 3, heartbeat_s: int = 30):
        self.r = client
        self.run_id = run_id
        self.p = f"kessler:{run_id}"
        self.max_attempts = max_attempts
        self.heartbeat_s = heartbeat_s

    # ---- producer side ---------------------------------------------------
    def put_blob(self, name: str, data: bytes, ttl_s: int = 6 * 3600) -> None:
        self.r.set(f"{self.p}:{name}", data, ex=ttl_s)

    def get_blob(self, name: str) -> bytes | None:
        return self.r.get(f"{self.p}:{name}")

    def enqueue(self, payloads: list[dict]) -> list[str]:
        ids = []
        pipe = self.r.pipeline()
        for pl in payloads:
            jid = uuid.uuid4().hex[:12]
            ids.append(jid)
            pipe.hset(f"{self.p}:job:{jid}", mapping={"payload": json.dumps(pl), "attempts": 0})
            pipe.expire(f"{self.p}:job:{jid}", 6 * 3600)
            pipe.rpush(f"{self.p}:pending", jid)
        pipe.execute()
        self.r.hincrby(f"{self.p}:metrics", "enqueued", len(ids))
        return ids

    def reap(self) -> int:
        """Requeue jobs held by workers whose heartbeat expired."""
        n = 0
        for key in self.r.scan_iter(f"{self.p}:processing:*"):
            worker = key.decode().rsplit(":", 1)[-1]
            if self.r.exists(f"{self.p}:heartbeat:{worker}"):
                continue
            while self.r.lmove(key, f"{self.p}:pending", "RIGHT", "LEFT") is not None:
                n += 1
                self.r.hincrby(f"{self.p}:metrics", "reaped", 1)
        return n

    def wait(self, ids: list[str], timeout_s: float = 3600, poll_s: float = 0.5, on_progress=None) -> dict[str, bytes]:
        results: dict[str, bytes] = {}
        t0 = time.time()
        while len(results) < len(ids):
            for jid in ids:
                if jid not in results:
                    data = self.r.get(f"{self.p}:result:{jid}")
                    if data is not None:
                        results[jid] = data
            dead = {d.decode() for d in self.r.lrange(f"{self.p}:dead", 0, -1)}
            if dead & set(ids):
                raise RuntimeError(f"jobs failed permanently: {sorted(dead & set(ids))}")
            if on_progress:
                on_progress(len(results), len(ids))
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"{len(ids) - len(results)} jobs unfinished after {timeout_s}s")
            self.reap()
            time.sleep(poll_s)
        return results

    def metrics(self) -> dict:
        raw = self.r.hgetall(f"{self.p}:metrics")
        return {k.decode(): float(v) for k, v in raw.items()}

    def cleanup(self) -> None:
        for key in self.r.scan_iter(f"{self.p}:*"):
            self.r.delete(key)

    # ---- worker side -----------------------------------------------------
    def beat(self, worker: str) -> None:
        self.r.set(f"{self.p}:heartbeat:{worker}", "1", ex=self.heartbeat_s)

    def claim(self, worker: str, block_s: float = 2.0) -> Job | None:
        self.beat(worker)
        jid = self.r.blmove(f"{self.p}:pending", f"{self.p}:processing:{worker}", block_s, "LEFT", "RIGHT")
        if jid is None:
            return None
        jid = jid.decode()
        key = f"{self.p}:job:{jid}"
        attempts = self.r.hincrby(key, "attempts", 1)
        self.r.hset(key, mapping={"worker": worker, "started": time.time()})
        payload = json.loads(self.r.hget(key, "payload"))
        return Job(jid, payload, attempts)

    def complete(self, worker: str, job: Job, result: bytes, seconds: float) -> None:
        pipe = self.r.pipeline()
        pipe.set(f"{self.p}:result:{job.id}", result, ex=6 * 3600)
        pipe.lrem(f"{self.p}:processing:{worker}", 1, job.id)
        pipe.hincrby(f"{self.p}:metrics", "completed", 1)
        pipe.hincrbyfloat(f"{self.p}:metrics", "job_seconds", seconds)
        pipe.hincrby(f"{self.p}:metrics", f"done_by:{worker}", 1)
        pipe.execute()

    def fail(self, worker: str, job: Job, error: str) -> None:
        pipe = self.r.pipeline()
        pipe.lrem(f"{self.p}:processing:{worker}", 1, job.id)
        pipe.hset(f"{self.p}:job:{job.id}", "error", error[:2000])
        pipe.hincrby(f"{self.p}:metrics", "failed_attempts", 1)
        if job.attempts >= self.max_attempts:
            pipe.rpush(f"{self.p}:dead", job.id)
        else:
            pipe.rpush(f"{self.p}:pending", job.id)  # retry
        pipe.execute()

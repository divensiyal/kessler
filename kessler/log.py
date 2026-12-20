"""Structured logging and per-stage metrics.

Every log line is one JSON object (easy to grep in GitHub Actions and to
ship to any log service). `RunMetrics` records how long each pipeline
stage took and the counts it produced; it is exported as status.json and
appended to runs.json, which the website's System panel and the monitor
workflow read.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = "".join(traceback.format_exception(*record.exc_info))[-4000:]
        return json.dumps(payload, default=str)


def setup_logging(level: str | None = None) -> None:
    root = logging.getLogger()
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers[:] = [handler]
    root.setLevel(level or os.environ.get("KESSLER_LOG_LEVEL", "INFO"))


def log_event(logger: logging.Logger, msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"fields": fields})


@dataclass
class StageRecord:
    name: str
    started: str
    seconds: float = 0.0
    ok: bool = True
    counts: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class RunMetrics:
    kind: str  # "daily" or "watch"
    run_id: str
    started: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    finished: str | None = None
    ok: bool = True
    stages: list[StageRecord] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str, logger: logging.Logger | None = None):
        logger = logger or logging.getLogger("kessler.pipeline")
        rec = StageRecord(name=name, started=datetime.now(UTC).isoformat(timespec="seconds"))
        self.stages.append(rec)
        t0 = time.perf_counter()
        log_event(logger, "stage start", stage=name)
        try:
            yield rec
        except Exception as exc:
            rec.ok = False
            rec.error = f"{type(exc).__name__}: {exc}"[:500]
            self.ok = False
            raise
        finally:
            rec.seconds = round(time.perf_counter() - t0, 2)
            log_event(logger, "stage end", stage=name, seconds=rec.seconds, ok=rec.ok, **rec.counts)

    def finish(self) -> None:
        self.finished = datetime.now(UTC).isoformat(timespec="seconds")

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "run_id": self.run_id,
            "started": self.started,
            "finished": self.finished,
            "ok": self.ok,
            "seconds": round(sum(s.seconds for s in self.stages), 1),
            "stages": [s.__dict__ for s in self.stages],
            "info": self.info,
        }

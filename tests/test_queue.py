"""The Redis job queue: delivery, retries, dead-lettering and crash recovery."""

import threading

import fakeredis
import pytest

from kessler.queue import JobQueue


@pytest.fixture
def q():
    return JobQueue(fakeredis.FakeRedis(), "test", max_attempts=2, heartbeat_s=1)


def test_jobs_complete_and_results_return(q):
    ids = q.enqueue([{"n": k} for k in range(5)])

    def work():
        while (job := q.claim("w1", block_s=0.2)) is not None:
            q.complete("w1", job, str(job.payload["n"] ** 2).encode(), 0.01)

    threading.Thread(target=work).start()
    res = q.wait(ids, timeout_s=10, poll_s=0.05)
    assert [int(res[i]) for i in ids] == [0, 1, 4, 9, 16]
    assert q.metrics()["completed"] == 5


def test_failed_job_is_retried_then_dead_lettered(q):
    [jid] = q.enqueue([{"n": 1}])
    job = q.claim("w1", block_s=0.2)
    q.fail("w1", job, "boom")
    job = q.claim("w1", block_s=0.2)  # retried
    assert job.attempts == 2
    q.fail("w1", job, "boom again")
    with pytest.raises(RuntimeError, match="failed permanently"):
        q.wait([jid], timeout_s=2, poll_s=0.05)


def test_jobs_of_a_dead_worker_are_requeued(q):
    [jid] = q.enqueue([{"n": 3}])
    assert q.claim("crashy", block_s=0.2) is not None
    q.r.delete(f"{q.p}:heartbeat:crashy")  # worker died: heartbeat expired
    assert q.reap() == 1
    job = q.claim("w2", block_s=0.2)
    assert job.id == jid


def test_long_jobs_keep_their_worker_alive_and_are_not_redone():
    """Regression: jobs longer than the heartbeat TTL must not be requeued and redone."""
    import time

    q = JobQueue(fakeredis.FakeRedis(), "long", heartbeat_s=1)
    ids = q.enqueue([{"n": k} for k in range(4)])
    runs = []

    def work(name):
        stop = q.start_heartbeat(name)
        while (job := q.claim(name, block_s=0.2)) is not None:
            runs.append(job.payload["n"])
            time.sleep(1.6)  # longer than the 1 s heartbeat TTL
            q.complete(name, job, b"ok", 1.6)
        stop.set()

    threads = [threading.Thread(target=work, args=(f"w{k}",)) for k in range(2)]
    for th in threads:
        th.start()
    q.wait(ids, timeout_s=20, poll_s=0.1)
    for th in threads:
        th.join()
    assert sorted(runs) == [0, 1, 2, 3]  # each job ran exactly once
    assert q.metrics().get("reaped", 0) == 0


def test_wait_fails_fast_when_workers_are_gone(q):
    ids = q.enqueue([{"n": 1}])
    with pytest.raises(RuntimeError, match="workers exited"):
        q.wait(ids, timeout_s=5, poll_s=0.05, alive=lambda: False)

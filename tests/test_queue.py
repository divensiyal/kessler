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

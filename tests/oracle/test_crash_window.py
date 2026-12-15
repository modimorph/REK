"""Crash between the durable counter write and the stored response must not charge the same request id twice."""
import numpy as np
import pytest

from custodian import reference
from custodian.oracle_worker import Worker
from rek.contracts import PROTO_REV
from test_worker_protocol import counters, query_header, sample


class Crash(BaseException):
    pass


def crash_then_restart(env, monkeypatch, tid, x, rid):
    first = Worker(env["private"])
    header, payload = query_header(tid, x, rid)

    def die(*args, **kwargs):
        raise Crash

    monkeypatch.setattr(first, "record", die)
    with pytest.raises(Crash):
        first.handle(header, payload)
    import os
    os.close(first.lock_fd)
    return Worker(env["private"]), header, payload


def test_identical_resend_after_crash_is_not_charged(env, monkeypatch):
    tid = env["tid"][0]
    x = sample(rows=2, width=8)
    second, header, payload = crash_then_restart(env, monkeypatch, tid, x, "c1")
    before = counters(env)[tid]
    assert before["attempts"] == 1
    resp, body, _ = second.handle(header, payload)
    assert resp["status"] == "ok"
    assert np.array_equal(np.frombuffer(body, dtype="<f4").reshape(x.shape), reference.rms(x, 1.3e-5))
    after = counters(env)[tid]
    assert after["attempts"] == 1 and after["elements"] == before["elements"]
    again = second.handle(header, payload)
    assert again[0] == resp and again[1] == body
    assert counters(env)[tid]["attempts"] == 1


def test_changed_bytes_after_crash_is_integrity(env, monkeypatch):
    tid = env["tid"][0]
    x = sample(rows=2, width=8)
    second, _, _ = crash_then_restart(env, monkeypatch, tid, x, "c2")
    header, payload = query_header(tid, x + np.float32(1), "c2")
    resp, body, _ = second.handle(header, payload)
    assert resp == {"rev": PROTO_REV, "status": "error", "request_id": "c2", "error": "integrity", "byte_count": 0}
    assert body == b""
    assert counters(env)[tid]["attempts"] == 1

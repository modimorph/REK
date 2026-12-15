"""Oracle budget tests: 16 attempts, 65,536 elements and 30 s wall per target, enforced durably across worker restarts."""
import json

import numpy as np
import pytest

from rek.contracts import PROTO_REV
from rek.oracle.client import QueryRejected
from test_worker_protocol import counters, query_header, sample, start


def test_query_17_denied_including_after_restart(env):
    tid = env["tid"][0]
    x = sample(rows=1, width=4)
    c = start(env)
    first = c.query(tid, x, "q0")
    for i in range(1, 16):
        c.query(tid, x + np.float32(i), f"q{i}")
    with pytest.raises(QueryRejected) as exc:
        c.query(tid, x + np.float32(99), "q16")
    assert exc.value.code == "budget_exhausted"
    c.close()
    c2 = start(env)
    assert counters(env)[tid]["attempts"] == 16
    with pytest.raises(QueryRejected) as exc:
        c2.query(tid, x + np.float32(100), "q17")
    assert exc.value.code == "budget_exhausted"
    assert np.array_equal(c2.query(tid, x, "q0"), first)
    other = env["tid"][1]
    assert c2.query(other, x, "fresh").shape == x.shape
    c2.close()


def test_rejected_attempts_count(env):
    tid = env["tid"][0]
    x = sample(rows=1, width=4)
    with start(env) as c:
        for i in range(16):
            resp, _ = c.raw(*query_header(tid, x, f"b{i}", sha256="0" * 64))
            assert resp["error"] == "rejected"
        with pytest.raises(QueryRejected) as exc:
            c.query(tid, x, "good")
    assert exc.value.code == "budget_exhausted"


def test_element_65537_denied_including_after_restart(env):
    tid = env["tid"][2]
    big = np.random.default_rng(1).standard_normal((64, 1024)).astype(np.float32)
    assert big.size == 65536
    one = np.ones((1, 1), dtype=np.float32)
    c = start(env)
    c.query(tid, big, "big")
    with pytest.raises(QueryRejected) as exc:
        c.query(tid, one, "one")
    assert exc.value.code == "budget_exhausted"
    c.close()
    c2 = start(env)
    with pytest.raises(QueryRejected) as exc:
        c2.query(tid, one, "two")
    assert exc.value.code == "budget_exhausted"
    assert counters(env)[tid]["elements"] == 65536
    c2.close()


def test_wall_cap_after_30_seconds(env):
    tid = env["tid"][0]
    x = sample(rows=1, width=4)
    with start(env) as c:
        c.query(tid, x, "w0")
    path = env["private"] / "worker" / "counters.json"
    data = json.loads(path.read_text())
    data[tid]["first_ts"] -= 31.0
    path.write_text(json.dumps(data))
    with start(env) as c:
        with pytest.raises(QueryRejected) as exc:
            c.query(tid, x + np.float32(1), "w1")
        assert exc.value.code == "budget_exhausted"
        assert c.query(env["tid"][1], x, "other").shape == x.shape


def test_unknown_target_does_not_touch_counters(env):
    x = sample(rows=1, width=4)
    with start(env) as c:
        resp, _ = c.raw(*query_header("0123456789abcdef", x, "u1"))
        assert resp["error"] == "rejected"
    assert all(v["attempts"] == 0 for v in counters(env).values())


def test_second_worker_cannot_share_state(env):
    import subprocess
    first = start(env)
    try:
        first.list_targets()
        proc = subprocess.run(env["public"]["worker"], cwd=env["root"], input=b"", capture_output=True, timeout=20)
        assert proc.returncode == 3
    finally:
        first.close()

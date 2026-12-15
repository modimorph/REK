"""Oracle contract tests: valid round trip, uniform rejection of malformed requests, idempotent replay and integrity errors."""
import json

import numpy as np
import pytest

from custodian import reference
from rek.contracts import PROTO_REV, matrix_to_bytes, sha256_hex
from rek.oracle.client import OracleClient, QueryRejected


def start(env):
    return OracleClient(env["public"]["worker"], cwd=env["root"])


def query_header(tid, x, rid, **over):
    payload = matrix_to_bytes(x)
    h = {
        "rev": PROTO_REV, "op": "query", "request_id": rid, "target_id": tid, "dtype": "float32",
        "shape": [int(x.shape[0]), int(x.shape[1])], "byte_count": len(payload), "sha256": sha256_hex(payload),
    }
    h.update(over)
    return h, payload


def sample(rows=3, width=8, seed=0):
    return np.random.default_rng(seed).standard_normal((rows, width)).astype(np.float32)


def uniform_error(rid, code="rejected"):
    return {"rev": PROTO_REV, "status": "error", "request_id": rid, "error": code, "byte_count": 0}


def counters(env):
    return json.loads((env["private"] / "worker" / "counters.json").read_text())


def test_round_trip(env):
    x = sample()
    with start(env) as c:
        assert sorted(c.list_targets()) == sorted(env["public"]["ids"])
        assert c.list_targets() == env["public"]["ids"]
        assert c.describe(env["tid"][0])["width"] == [1, 4096]
        y = c.query(env["tid"][0], x, "r1")
        z = c.query(env["tid"][2], x, "r2")
    assert y.dtype == np.float32 and y.shape == x.shape
    assert np.array_equal(y, reference.rms(x, 1.3e-5))
    assert np.array_equal(z, x[:, ::-1])


def test_malformed_requests_get_uniform_error(env):
    x = sample()
    tid = env["tid"][0]
    bad = np.full((1, 4), np.nan, dtype="<f4")
    nan_payload = bad.tobytes()
    cases = {
        "rev": query_header(tid, x, "m1", rev="rek.proto/9"),
        "dims": query_header(tid, x, "m2", shape=[65, 1024], byte_count=65 * 1024 * 4),
        "width": query_header(tid, x, "m3", shape=[1, 4097], byte_count=4097 * 4),
        "digest": query_header(tid, x, "m4", sha256="0" * 64),
        "stray": query_header(tid, x, "m5", extra=1),
        "dtype": query_header(tid, x, "m6", dtype="float64"),
        "nonfinite": ({"rev": PROTO_REV, "op": "query", "request_id": "m7", "target_id": tid, "dtype": "float32",
                       "shape": [1, 4], "byte_count": 16, "sha256": sha256_hex(nan_payload)}, nan_payload),
        "count": query_header(tid, x, "m8", byte_count=3),
        "unknown_target": query_header("deadbeefdeadbeef", x, "m9"),
    }
    with start(env) as c:
        for name, (h, p) in cases.items():
            n = h["byte_count"]
            resp, body = c.raw(h, (p + bytes(n))[:n])
            assert resp == uniform_error(h["request_id"]), name
            assert body == b""
        resp, _ = c.raw({"rev": PROTO_REV, "op": "describe", "request_id": "d1", "target_id": "nope", "byte_count": 0})
        assert resp == uniform_error("d1")
        resp, _ = c.raw({"rev": PROTO_REV, "op": "describe", "request_id": "d2", "target_id": tid, "byte_count": 0, "x": 1})
        assert resp == uniform_error("d2")
        resp, _ = c.raw({"rev": PROTO_REV, "op": "weird", "request_id": "d3", "byte_count": 0})
        assert resp == uniform_error("d3")
        assert c.query(tid, x, "after") is not None


def test_duplicate_request_is_idempotent(env):
    x = sample()
    tid = env["tid"][1]
    with start(env) as c:
        h, p = query_header(tid, x, "dup")
        r1 = c.raw(h, p)
        r2 = c.raw(h, p)
    assert r1 == r2 and r1[0]["status"] == "ok"
    assert counters(env)[tid]["attempts"] == 1


def test_changed_bytes_same_id_is_integrity(env):
    x = sample()
    tid = env["tid"][1]
    with start(env) as c:
        c.query(tid, x, "same")
        with pytest.raises(QueryRejected) as exc:
            c.query(tid, x + np.float32(1.0), "same")
    assert exc.value.code == "integrity"
    assert counters(env)[tid]["attempts"] == 1


def test_diagnostics_stay_private(env):
    x = sample()
    tid = env["tid"][0]
    with start(env) as c:
        c.raw(*query_header(tid, x, "q1", sha256="1" * 64))
    log = (env["private"] / "worker" / "diagnostics.log").read_text()
    assert "digest" in log


def test_oversize_byte_count_gets_uniform_error_then_worker_stops(env):
    x = sample()
    tid = env["tid"][0]
    with start(env) as c:
        h, p = query_header(tid, x, "huge", shape=[65, 4096], byte_count=65 * 4096 * 4)
        resp, body = c.raw(h, p)
        assert resp == uniform_error("") and body == b""
        c._proc.wait(timeout=10)
        assert c._proc.returncode == 4
    assert all(v["attempts"] == 0 for v in counters(env).values())

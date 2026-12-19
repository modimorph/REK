"""Adversarial wire tests for the v2 oracle worker: malformed frames, oversize, integrity, replay, budgets across a crash and path traversal."""
import json
import os
import struct
import subprocess
import time

import pytest

import oracle_worker
import store
import wire
from conftest import CV2, WORKER_PY, describe, query

LIST = {"rev": wire.REV, "op": "list", "request_id": "l1", "byte_count": 0}


def targets(c):
    h, _ = c.call(LIST)
    return h["targets"]


def first_with(c, root, names):
    for tid in targets(c):
        if describe(c, tid)["contract"]["inputs"] == names:
            return tid
    pytest.skip("no target with that contract")


def test_list_describe_query_roundtrip(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    h, body = c.call(*query(tid, ["x"]))
    assert h["status"] == "ok" and len(body) == h["byte_count"] == 2 * 8 * 4
    assert set(h) == {"rev", "status", "request_id", "outputs", "byte_count"}
    assert h["outputs"][0]["name"] == "out" and wire.sha256_hex(body) == h["outputs"][0]["sha256"]


@pytest.mark.parametrize("raw", [
    struct.pack(">I", 5) + b"{bad}",
    struct.pack(">I", 9000) + b"{}",
    struct.pack(">I", 0),
    struct.pack(">I", 2) + b"[]",
])
def test_malformed_frames_get_uniform_reject_and_close(fresh_root, client_factory, raw):
    c = client_factory(fresh_root)
    c.send_raw(raw + b"\x00" * 16)
    hb, h, _ = c.recv_raw()
    assert h == {"rev": wire.REV, "status": "error", "request_id": "", "error": "rejected", "byte_count": 0}
    assert c.p.wait(timeout=10) == 2


def test_oversize_payload_rejected(fresh_root, client_factory):
    c = client_factory(fresh_root)
    hdr = {"rev": wire.REV, "op": "query", "request_id": "big", "target_id": "t000000000000", "inputs": [], "byte_count": wire.MAX_PAYLOAD_BYTES + 1}
    c.send(hdr)
    _, h, _ = c.recv_raw()
    assert h["error"] == "rejected" and h["request_id"] == ""


def test_duplicate_and_extra_keys_rejected(fresh_root, client_factory):
    c = client_factory(fresh_root)
    body = b'{"byte_count":0,"op":"list","op":"list","request_id":"a","rev":"rek.proto/2"}'
    c.send_raw(struct.pack(">I", len(body)) + body)
    _, h, _ = c.recv_raw()
    assert h["error"] == "rejected"
    c = client_factory(fresh_root)
    h, _ = c.call(dict(LIST, extra=1))
    assert h["error"] == "rejected" and h["request_id"] == "l1"
    h, _ = c.call(dict(LIST, rev="rek.proto/1"))
    assert h["error"] == "rejected"
    assert targets(c)


def test_digest_mismatch_is_integrity(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    hdr, payload = query(tid, ["x"])
    hdr["inputs"][0]["sha256"] = "0" * 64
    h, _ = c.call(hdr, payload)
    assert h["error"] == "integrity"


def test_replay_same_bytes_and_changed_bytes(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    hdr, payload = query(tid, ["x"], rid="rep")
    c.send(hdr, payload)
    first = c.recv_raw()
    c.send(hdr, payload)
    second = c.recv_raw()
    assert first == second
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["queries"] == 1
    hdr2, payload2 = query(tid, ["x"], rid="rep", seed=5)
    h, _ = c.call(hdr2, payload2)
    assert h["error"] == "integrity"


def test_query_budget_survives_worker_restart(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    for i in range(20):
        h, _ = c.call(*query(tid, ["x"], rows=1, width=2, rid=f"a{i}"))
        assert h["status"] == "ok"
    c.close()
    c2 = client_factory(fresh_root)
    for i in range(4):
        h, _ = c2.call(*query(tid, ["x"], rows=1, width=2, rid=f"b{i}"))
        assert h["status"] == "ok"
    h, _ = c2.call(*query(tid, ["x"], rows=1, width=2, rid="b-over"))
    assert h["error"] == "budget_exhausted"


def test_rejected_attempts_count(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    hdr, payload = query(tid, ["x"], rid="bad0")
    hdr["inputs"][0]["shape"] = [3, 8]
    hdr["inputs"][0]["byte_count"] = 3 * 8 * 4
    h, _ = c.call(hdr, payload)
    assert h["error"] == "rejected"
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["queries"] == 1 and st["elements"] == 0


def test_element_budget(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    h, _ = c.call(*query(tid, ["x"], rows=64, width=2048, rid="e1"))
    assert h["status"] == "ok"
    h, _ = c.call(*query(tid, ["x"], rows=1, width=1, rid="e2"))
    assert h["error"] == "budget_exhausted"


def test_time_budget(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    h, _ = c.call(*query(tid, ["x"], rid="t1"))
    assert h["status"] == "ok"
    c.close()
    path = os.path.join(fresh_root, "state", "dev", f"{tid}.json")
    st = store.read_json(path)
    st["first_query"] = time.time() - 61.0
    store.atomic_write_json(path, st)
    c2 = client_factory(fresh_root)
    h, _ = c2.call(*query(tid, ["x"], rid="t2"))
    assert h["error"] == "budget_exhausted"


def test_crash_between_charge_and_reply_is_charged_exactly_once(fresh_root, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w = oracle_worker.Worker("dev")
    tid = next(t for t in w.ids if w.targets[t]["contract"]["inputs"] == ["x"])
    hdr, payload = query(tid, ["x"], rid="crash")

    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(oracle_worker, "compute", boom)
    with pytest.raises(KeyboardInterrupt):
        w.handle(hdr, payload)
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["queries"] == 1 and "crash" in st["pending"]
    monkeypatch.undo()
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w2 = oracle_worker.Worker("dev")
    kind, raw = w2.handle(hdr, payload)
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert kind == "raw" and st["queries"] == 1 and st["pending"] == {}
    hdr2, payload2 = query(tid, ["x"], rid="crash", seed=9)
    with pytest.raises(oracle_worker.Reply) as e:
        w2.handle(hdr2, payload2)
    assert e.value.code == "integrity"


@pytest.mark.parametrize("batch", ["../A", "A/../../x", "Z", "C/../A", ""])
def test_worker_rejects_batch_path_traversal(fresh_root, batch):
    env = {"PATH": "/usr/bin:/bin", "REK_CUSTODIAN_V2_HOME": fresh_root}
    r = subprocess.run([WORKER_PY, "-I", os.path.join(CV2, "oracle_worker.py"), "--batch", batch], env=env, capture_output=True, input=b"")
    assert r.returncode == 2 and r.stdout == b""


def test_target_id_traversal_rejected(fresh_root, client_factory):
    c = client_factory(fresh_root)
    for tid in ["../batches/dev/secret", "/etc/passwd", "t" + "0" * 12]:
        h, _ = c.call(*query(tid, ["x"], rid="tt"))
        assert h["error"] == "rejected"
        h = describe(c, tid, rid="dd")
        assert h["error"] == "rejected"
    assert not os.path.exists(os.path.join(fresh_root, "state", "dev", "..", "batches"))


def test_nonfinite_and_out_of_bound_inputs_rejected(fresh_root, client_factory):
    from custodian_v2_conftest import tensor
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    for i, bad in enumerate([float("nan"), float("inf"), 5000.0]):
        s, d = tensor("x", 1, 2, values=[bad, 0.0])
        h, _ = c.call({"rev": wire.REV, "op": "query", "request_id": f"nf{i}", "target_id": tid, "inputs": [s], "byte_count": len(d)}, d)
        assert h["error"] == "rejected"


def test_worker_with_wrong_input_names_rejected(fresh_root, client_factory):
    c = client_factory(fresh_root)
    tid = first_with(c, fresh_root, ["x"])
    h, _ = c.call(*query(tid, ["x", "w"], rid="names"))
    assert h["error"] == "rejected"

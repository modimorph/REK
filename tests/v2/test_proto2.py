"""rek.proto/2 tests against the public dev oracle: contract, input-order independence, replay, integrity and budget."""
import numpy as np
import pytest

from rek.v2.dev_oracle import reference
from rek.v2.proto import PROTO2, OracleClient2, QueryRejected, pack_tensors
from rek.v2.solve import design

TID = "dev-fused-add-rms-wb"


def test_describe_contract(oracle):
    c = oracle.describe(TID)
    assert c["inputs"] == ["x", "r", "w", "b"] and c["outputs"] == ["out", "residual"]
    assert c["budget"] == {"queries": 24, "elements": 131072, "seconds": 60.0}


def test_swapped_input_order_is_resolved_by_name(oracle):
    d = design(11, 4, 7, ("x", "r", "w", "b"))
    a = oracle.query(TID, d, ["out", "residual"])
    b = oracle.query(TID, d, ["out", "residual"], order=["b", "w", "r", "x"])
    assert np.array_equal(a["out"], b["out"]) and np.array_equal(a["residual"], b["residual"])
    want = reference(TID, d)
    assert np.array_equal(a["out"], want["out"])


def test_replay_and_integrity(oracle):
    d = design(12, 2, 5, ("x", "r", "w", "b"))
    a = oracle.query(TID, d, ["out", "residual"], request_id="same")
    b = oracle.query(TID, d, ["out", "residual"], request_id="same")
    assert np.array_equal(a["out"], b["out"])
    d2 = dict(d, x=d["x"] + 1.0)
    with pytest.raises(QueryRejected) as e:
        oracle.query(TID, d2, ["out", "residual"], request_id="same")
    assert e.value.code == "integrity"


def test_bad_digest_and_wrong_inputs(oracle):
    d = design(13, 2, 5, ("x", "r", "w", "b"))
    entries, payload = pack_tensors([(n, d[n]) for n in ("x", "r", "w", "b")])
    entries[0]["sha256"] = "0" * 64
    resp, _ = oracle.raw({"rev": PROTO2, "op": "query", "request_id": "z1", "target_id": TID, "inputs": entries, "byte_count": len(payload)}, payload)
    assert resp["status"] == "error" and resp["error"] == "integrity"
    with pytest.raises(QueryRejected) as e:
        oracle.query(TID, {"x": d["x"], "r": d["r"], "w": d["w"]}, ["out", "residual"])
    assert e.value.code == "rejected"


def test_budget_exhausted_after_24_queries(oracle):
    d = design(14, 1, 3, ("x",))
    for i in range(24):
        oracle.query("dev-softmax", d, ["out"], request_id=f"b{i}")
    with pytest.raises(QueryRejected) as e:
        oracle.query("dev-softmax", d, ["out"], request_id="b24")
    assert e.value.code == "budget_exhausted"


def test_nonfinite_output_is_rejected(oracle):
    d = {"x": np.zeros((1, 4), dtype=np.float32)}
    with pytest.raises(QueryRejected) as e:
        oracle.query("dev-maxabs-norm", {"x": np.full((1, 4), 5000.0, dtype=np.float32)}, ["out"])
    assert e.value.code == "rejected"
    y = oracle.query("dev-l2-inside", d, ["out"])
    assert np.all(y["out"] == 0.0)

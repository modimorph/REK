"""Negative targets show out-of-grammar behaviour under generic probes (call dependence, row coupling, column-permutation breakage) through the real worker."""
import random

import pytest

import oracle_worker
import store
from conftest import query


def run(w, tid, x, rid):
    import wire
    rows, width = len(x), len(x[0])
    data = wire.f32_to_bytes([v for row in x for v in row])
    spec = {"name": "x", "dtype": "float32", "shape": [rows, width], "byte_count": len(data), "sha256": wire.sha256_hex(data)}
    hdr = {"rev": wire.REV, "op": "query", "request_id": rid, "target_id": tid, "inputs": [spec], "byte_count": len(data)}
    _, raw = w.handle(hdr, data)
    import struct
    (n,) = struct.unpack(">I", raw[:4])
    vals = wire.f32_from_bytes(raw[4 + n:])
    return [vals[i * width:(i + 1) * width] for i in range(rows)]


def probes(w, tid):
    rng = random.Random(3)
    x = [[rng.uniform(-2, 2) for _ in range(9)] for _ in range(3)]
    a = run(w, tid, x, "p1")
    b = run(w, tid, x, "p2")
    call_dependent = a != b
    alone = run(w, tid, [x[1]], "p3")[0]
    row_coupled = any(abs(u - v) > 1e-6 * (1 + abs(v)) for u, v in zip(alone, a[1]))
    perm = list(range(9))
    rng.shuffle(perm)
    xp = [[row[j] for j in perm] for row in x]
    c = run(w, tid, xp, "p4")
    col_broken = any(abs(c[i][k] - a[i][perm[k]]) > 1e-6 * (1 + abs(a[i][perm[k]])) for i in range(3) for k in range(9))
    return call_dependent or row_coupled or col_broken


@pytest.mark.parametrize("batch", ["A", "B"])
def test_most_negatives_caught_by_generic_probes(fresh_root, monkeypatch, batch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w = oracle_worker.Worker(batch)
    neg = [t for t in w.secret["targets"] if t["class"] == "negative"]
    sup = [t for t in w.secret["targets"] if t["class"] == "supported" and t["contract"]["inputs"] == ["x"]]
    caught = sum(probes(w, t["id"]) for t in neg)
    assert len(neg) == 5 and caught >= 3
    assert not any(probes(w, t["id"]) for t in sup)

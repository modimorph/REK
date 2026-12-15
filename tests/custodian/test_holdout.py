"""Holdout tests: 192 cases per target, data class properties, determinism and expected outputs from the independent reference."""
import time

import numpy as np

from custodian import holdout, reference
from custodian.manifest import entry
from rek.contracts import validate_matrix


def by_class(cases):
    out = {c: [] for c in range(1, 9)}
    for cid, x in cases:
        out[int(cid[-1])].append((cid, x))
    return out


def test_grid_and_contract(dev):
    tid = dev["tid"][0]
    cs = holdout.cases(dev["private"], tid)
    assert len(cs) == 192 and len({c for c, _ in cs}) == 192
    assert sorted({x.shape[1] for _, x in cs}) == [1, 2, 7, 31, 32, 33, 127, 128, 129, 511, 1024, 4096]
    assert sorted({x.shape[0] for _, x in cs}) == [1, 9]
    for _, x in cs:
        validate_matrix(x)
    again = holdout.cases(dev["private"], tid)
    assert all(a == b and np.array_equal(x, y) for (a, x), (b, y) in zip(cs, again))
    other = holdout.cases(dev["private"], dev["tid"][1])
    assert not np.array_equal(cs[10][1], other[10][1])


def test_data_classes(dev):
    cls = by_class(holdout.cases(dev["private"], dev["tid"][0]))
    zero = [x for _, x in cls[4]]
    assert all(not x.any() for x in zero)
    assert any(np.signbit(x).any() for x in zero) and any(not np.signbit(x).all() for x in zero)
    for _, x in cls[5]:
        assert np.all(x == x[:, :1]) and np.all(x != 0)
    for _, x in cls[6]:
        if x.shape[1] > 1:
            assert np.all(np.abs(np.abs(x) - 1.0) < 0.0101) and np.any(x != x[:, :1])
    for _, x in cls[7]:
        assert np.all((np.abs(x) == 32).sum(axis=1) == 1) and np.all((x != 0).sum(axis=1) == 1)
    for cid, x in cls[8]:
        k = min(x.shape[1], 4)
        assert np.all(np.abs(x[:, :k]) == 256.0) and np.all(np.abs(x) <= 256.0)
        if x.shape[1] >= 4:
            assert np.array_equal(x[:, 0], x[:, 2]) and np.array_equal(x[:, 1], x[:, 3])
    for _, x in cls[3]:
        mags = np.abs(x).max(axis=1)
        assert np.all(mags < 1e-1) and np.all(mags > 0)


def test_expected_matches_reference_and_caches(dev):
    tid = dev["tid"][0]
    ent = entry(dev["private"], tid)
    cs = holdout.cases(dev["private"], tid)
    t0 = time.perf_counter()
    first = holdout.expected(dev["private"], tid, cs[0][0])
    build = time.perf_counter() - t0
    assert (dev["private"] / "holdout_cache" / f"{tid}.npz").exists()
    t0 = time.perf_counter()
    last = holdout.expected(dev["private"], tid, cs[-1][0])
    cached = time.perf_counter() - t0
    assert cached < build
    assert np.array_equal(first, reference.apply_entry(ent, cs[0][1]))
    assert np.array_equal(last, reference.apply_entry(ent, cs[-1][1]))


def test_cache_invalidated_when_manifest_changes(dev):
    tid = dev["tid"][0]
    cid = holdout.cases(dev["private"], tid)[3][0]
    holdout.expected(dev["private"], tid, cid)
    from custodian.manifest import load_manifest
    from rek.contracts import canonical_json
    m = load_manifest(dev["private"])
    m["targets"][tid]["params"]["epsilon"] = 5e-4
    (dev["private"] / "manifest.json").write_bytes(canonical_json(m))
    changed = holdout.expected(dev["private"], tid, cid)
    x = dict(holdout.cases(dev["private"], tid))[cid]
    assert np.array_equal(changed, reference.rms(x, 5e-4))

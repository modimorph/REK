"""Native scipy erf/erfc acceleration tests: availability and fallback paths, parity with math and mpmath, edge values, dtype and shape preservation, standalone isolation and deterministic bytes."""
import builtins
import importlib.util
import math
import sys

import numpy as np
import pytest

from rek.backends.cpu import run_cpu_module
from rek.contracts import make_ir
from rek.emit.cpu import render_cpu
from rek.v2 import ir as IR
from rek.v2.emit_cpu import render_cpu as render_v2

scipy_special = pytest.importorskip("scipy.special")
mpmath = pytest.importorskip("mpmath")

EDGE = np.array([0.0, -0.0, 1e-300, -1e-300, 5e-324, -5e-324, 1e-8, 0.5, -0.5, 1.0, 3.0, -3.0, 5.9, 6.0, 6.1, -6.0, 26.5, -26.5, 27.3, -27.3, 40.0, -40.0, 1e10, -1e10, np.inf, -np.inf, np.nan])
RNG = np.random.default_rng(20261216)
WIDE = np.concatenate([RNG.normal(size=4000), RNG.uniform(-9, 9, size=4000), RNG.uniform(-40, 40, size=2000)])


def load(path, name, hide_scipy):
    saved = {k: v for k, v in sys.modules.items() if k == "scipy" or k.startswith("scipy.")}
    real_import = builtins.__import__

    def guarded(name_, *a, **k):
        if hide_scipy and (name_ == "scipy" or name_.startswith("scipy.")):
            raise ImportError("scipy hidden for test")
        return real_import(name_, *a, **k)

    if hide_scipy:
        builtins.__import__ = guarded
        for k in saved:
            del sys.modules[k]
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        builtins.__import__ = real_import
        sys.modules.update(saved)
    return mod


def gelu_graph():
    g = IR.Graph()
    x = g.input("x")
    inner = g.binary("add", g.const(1.0), g.unary("erf", g.binary("mul", x, g.const(1.0 / math.sqrt(2.0)))))
    out = g.binary("mul", g.binary("mul", x, g.const(0.5)), inner)
    return g, {"out": out}, ("x",)


def softmax_graph():
    g = IR.Graph()
    x = g.input("x")
    e = g.unary("exp", g.binary("sub", x, g.reduce("max", x)))
    return g, {"out": g.binary("div", e, g.reduce("sum", e))}, ("x",)


def write_v2(tmp_path, graph, name):
    g, roots, inputs = graph
    p = tmp_path / f"{name}.py"
    p.write_bytes(render_v2(g, roots, inputs))
    return p


@pytest.fixture
def fresh_state():
    saved = dict(IR._ERF_STATE)
    IR._ERF_STATE.clear()
    yield
    IR._ERF_STATE.clear()
    IR._ERF_STATE.update(saved)


def same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def test_ir_erf_native_matches_math_within_ulps(fresh_state):
    assert IR.erf_backend() == "scipy.special.erf"
    got = IR._erf(np.concatenate([EDGE, WIDE]))
    ref = IR.erf_math(np.concatenate([EDGE, WIDE]))
    assert got.dtype == np.float64 and got.shape == ref.shape
    finite = np.isfinite(ref)
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.max(np.abs(got[finite] - ref[finite])) <= 4e-16
    assert np.array_equal(np.signbit(got[finite & (ref == 0)]), np.signbit(ref[finite & (ref == 0)]))
    assert list(IR._erf(np.array([np.inf, -np.inf]))) == [1.0, -1.0]


def test_ir_erf_against_mpmath(fresh_state):
    mpmath.mp.prec = 200
    pts = [float(v) for v in np.concatenate([EDGE[np.isfinite(EDGE)][:20], WIDE[:300]])]
    got = IR._erf(np.array(pts))
    for p, g in zip(pts, got):
        t = float(mpmath.erf(mpmath.mpf(p)))
        assert abs(g - t) <= 2 * math.ulp(t) + 1e-300


def test_ir_erf_fallback_when_scipy_missing(fresh_state, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.special", None)
    assert IR.erf_backend() == "math.erf"
    v = np.concatenate([EDGE, WIDE])
    assert same(IR._erf(v), IR.erf_math(v))


def test_ir_erf_dtype_shape_scalar_semantics(fresh_state):
    for arr in (np.float32(0.3), np.float64(0.3), 0.3, np.zeros((0,)), np.zeros((0, 3)), np.arange(6, dtype=np.float32).reshape(2, 3), np.array([1, 2, 3])):
        got, ref = IR._erf(arr), IR.erf_math(arr)
        assert isinstance(got, np.ndarray) and got.dtype == np.float64
        assert got.shape == ref.shape == np.shape(arr)
        assert np.allclose(got, ref, rtol=0, atol=4e-16)
    nonc = np.asfortranarray(WIDE[:12].reshape(3, 4))
    assert np.allclose(IR._erf(nonc), IR.erf_math(nonc), rtol=0, atol=4e-16)
    assert np.allclose(IR._erf(WIDE[::3]), IR.erf_math(WIDE[::3]), rtol=0, atol=4e-16)


def test_ir_graph_const_folding_uses_scalar_path(fresh_state):
    g = IR.Graph()
    node = g.unary("erf", g.const(0.5))
    assert g.nodes[node].op == "const" and abs(g.nodes[node].value - math.erf(0.5)) <= 1e-16


def rel_close(a, b, tol):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fin = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(np.isnan(a), np.isnan(b)) or not np.array_equal(a[~fin & ~np.isnan(a)], b[~fin & ~np.isnan(b)]):
        return False
    return bool(np.all(np.abs(a[fin] - b[fin]) <= tol * np.maximum(np.abs(b[fin]), 1e-30)))


def oracle_gelu(x):
    def one(v):
        if np.isnan(v):
            return np.nan
        if np.isinf(v):
            return v if v > 0 else -0.0
        m = mpmath.mpf(float(v))
        return float(m / 2 * mpmath.erfc(-m / mpmath.sqrt(2)))

    return np.array([[one(v) for v in row] for row in x.astype(np.float64)])


def v1_input(width, rows=7, seed=3):
    r = np.random.default_rng(seed)
    x = r.normal(size=(rows, width)) * 3
    x[0, :min(width, 6)] = [0.0, -0.0, np.inf, -np.inf, 40.0, -40.0][: min(width, 6)]
    if rows > 2:
        x[1, 0] = np.nan
    return np.ascontiguousarray(x.astype("<f4"))


@pytest.mark.parametrize("width", [1, 2, 33, 128, 1000])
def test_v1_gelu_available_vs_fallback_vs_oracle(tmp_path, width):
    p = tmp_path / "gelu.py"
    p.write_bytes(render_cpu(make_ir("gelu_exact", None)))
    fast, slow = load(p, "k_fast", False), load(p, "k_slow", True)
    assert fast.ERF_BACKEND == "scipy.special.erfc" and slow.ERF_BACKEND == "math.erfc"
    x = v1_input(width)
    a, b = fast.run(x), slow.run(x)
    assert a.dtype == np.float32 and a.shape == x.shape and a.flags["C_CONTIGUOUS"]
    assert rel_close(a, b, 2 ** -22)
    assert rel_close(a, oracle_gelu(x).astype(np.float32), 2 ** -20)
    assert np.array_equal(np.signbit(a[x == -np.inf]), np.signbit(b[x == -np.inf]))


def test_v1_standalone_isolated_run_matches(tmp_path):
    p = tmp_path / "gelu.py"
    p.write_bytes(render_cpu(make_ir("gelu_exact", None)))
    x = v1_input(64)
    out = run_cpu_module(p, {"x": x})["x"]
    assert np.allclose(out, load(p, "k", True).run(x), rtol=2 ** -22, atol=0, equal_nan=True)


def test_v1_bytes_deterministic_and_irrelevant_kernels_have_no_scipy():
    ir = make_ir("gelu_exact", None)
    assert render_cpu(ir) == render_cpu(ir)
    assert b"scipy" in render_cpu(ir)
    for fam, eps in (("softmax", None), ("silu", None), ("gelu_tanh", None), ("rms", 1e-6), ("layer", 1e-5), ("l2", 1e-6), ("rms_out", 1e-6)):
        src = render_cpu(make_ir(fam, eps))
        assert b"scipy" not in src and b"ERF_BACKEND" not in src
        assert b"numpy and the Python standard library only" in src


def test_v1_irrelevant_kernel_does_not_import_scipy(tmp_path):
    p = tmp_path / "silu.py"
    p.write_bytes(render_cpu(make_ir("silu", None)))
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "scipy" or k.startswith("scipy.")}
    try:
        load(p, "k_silu", False)
        assert not any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    finally:
        sys.modules.update(saved)


def test_v2_erf_module_backend_and_parity(tmp_path):
    p = write_v2(tmp_path, gelu_graph(), "gelu")
    fast, slow = load(p, "v2_fast", False), load(p, "v2_slow", True)
    assert fast.ERF_BACKEND == "scipy.special.erf" and slow.ERF_BACKEND == "math.erf"
    x = np.concatenate([EDGE[np.isfinite(EDGE)], WIDE[:100]])
    x = np.resize(x, (6, 40)).astype(np.float64)
    for dt in (np.float32, np.float64):
        a, b = fast.run(x=x.astype(dt))["out"], slow.run(x=x.astype(dt))["out"]
        assert a.dtype == np.float32 and a.shape == x.shape
        assert np.allclose(a, b, rtol=2 ** -22, atol=0, equal_nan=True)
    g, roots, _ = gelu_graph()
    ref = IR.evaluate(g, roots, {"x": x})["out"]
    assert np.allclose(fast.run(x=x)["out"], ref.astype(np.float32), rtol=2 ** -22, atol=0)


def test_v2_non_erf_module_has_no_scipy_and_no_backend(tmp_path):
    src = render_v2(*softmax_graph())
    assert b"scipy" not in src and b"ERF_BACKEND" not in src
    assert render_v2(*gelu_graph()) == render_v2(*gelu_graph())
    assert b"scipy" in render_v2(*gelu_graph())


def test_v2_erf_module_scalar_const_and_tails(tmp_path):
    g = IR.Graph()
    x = g.input("x")
    out = g.binary("add", x, g.unary("erf", g.binary("mul", g.reduce("max", x), g.const(0.25))))
    p = write_v2(tmp_path, (g, {"out": out}, ("x",)), "tail")
    for hide in (False, True):
        m = load(p, f"tail_{hide}", hide)
        for w in (1, 3, 17):
            xv = np.linspace(-3, 3, 5 * w).reshape(5, w).astype(np.float32)
            got = m.run(x=xv)["out"]
            ref = IR.evaluate(g, {"out": out}, {"x": xv})["out"].astype(np.float32)
            assert got.shape == xv.shape and np.allclose(got, ref, rtol=2 ** -22, atol=0)
        with pytest.raises(ValueError):
            m.run(x=np.zeros((0, 3), np.float32))

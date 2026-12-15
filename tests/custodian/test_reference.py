"""Reference tests: closed-form examples, stable softmax and sigmoid, GELU separation and protected zero denominators."""
import math

import numpy as np

from custodian import reference as ref
from rek.contracts import TOLERANCES


def m(*rows):
    return np.array(rows, dtype=np.float32)


def test_closed_form_examples():
    assert np.allclose(ref.l2(m([3, 4]), 0.0), [[0.6, 0.8]], atol=1e-7)
    assert np.allclose(ref.rms(m([3, 4]), 1e-5), 3 / math.sqrt(12.5 + 1e-5) * np.array([[1, 4 / 3]]), atol=1e-6)
    assert np.allclose(ref.layer(m([1, 3]), 1e-5), [[-1, 1]], atol=1e-4)
    assert np.allclose(ref.rms_out(m([3, 4]), 0.5), [[3 / (math.sqrt(12.5) + 0.5), 4 / (math.sqrt(12.5) + 0.5)]], atol=1e-6)
    assert np.allclose(ref.gain_norm(m([1, 3]), 1.5, 1e-5), [[-1.5, 1.5]], atol=1e-4)
    assert np.array_equal(ref.reverse(m([1, 2, 3])), m([3, 2, 1]))
    assert np.array_equal(ref.square(m([-3, 2])), m([9, 4]))
    assert np.allclose(ref.affine(m([0, 2]), 0.5, 0.25), [[0.25, 1.25]])


def test_softmax_stable_for_large_inputs():
    y = ref.softmax(m([4000, 4000, 3999]))
    e = math.exp(-1)
    assert np.all(np.isfinite(y))
    assert np.allclose(y, np.array([[1, 1, e]]) / (2 + e), rtol=1e-6)
    assert abs(float(y.astype(np.float64).sum()) - 1.0) < 1e-6
    far = ref.softmax(m([0, -4000]))
    assert far[0, 0] == 1.0 and far[0, 1] == 0.0


def test_silu_saturation_both_branches():
    y = ref.silu(m([4000, 100, 30, 0, -30, -100, -4000])).astype(np.float64)
    assert np.all(np.isfinite(y))
    assert y[0, 0] == 4000.0 and abs(y[0, 3]) == 0.0
    assert math.isclose(y[0, 4], -30 * math.exp(-30) / (1 + math.exp(-30)), rel_tol=1e-6)
    assert abs(y[0, 5]) < 1e-40 and abs(y[0, 6]) == 0.0
    assert abs(y[0, 2] - 30.0) < 1e-5


def test_gelu_exact_and_tanh_differ_where_it_matters():
    xs = m(np.linspace(1.0, 3.0, 201).tolist())
    a = ref.gelu_exact(xs).astype(np.float64)
    b = ref.gelu_tanh(xs).astype(np.float64)
    atol, rtol = TOLERANCES["cpu"]
    exceed = np.abs(a - b) > atol + rtol * np.abs(a)
    assert exceed.sum() > 100
    assert abs(a[0, 100] - 1.9544997) < 1e-6
    assert abs(b[0, 100] - 1.9545977) < 1e-6


def test_zero_rows_protected_by_epsilon():
    z = np.zeros((2, 5), dtype=np.float32)
    for fn in (ref.rms, ref.layer, ref.l2, ref.rms_out):
        y = fn(z, 1e-7)
        assert np.all(np.isfinite(y)) and not np.any(y)
    assert np.allclose(ref.softmax(z), 0.2)


def test_output_is_single_float32_cast():
    x = np.random.default_rng(3).standard_normal((3, 33)).astype(np.float32)
    y = ref.rms(x, 1e-5)
    xs = x.astype(np.float64)
    exact = xs / np.sqrt((xs * xs).mean(axis=1, keepdims=True) + 1e-5)
    assert y.dtype == np.float32
    assert np.max(np.abs(y.astype(np.float64) - exact)) <= 1e-7


def test_apply_checks_parameter_names():
    import pytest
    with pytest.raises(ValueError):
        ref.apply("rms", {}, m([1.0]))

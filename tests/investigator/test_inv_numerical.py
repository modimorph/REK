"""Numerical tests for investigator predictors and epsilon fitting: closed forms, stability, GELU separation, zero denominators, shifted rows and fit checks."""
import math

import numpy as np
import pytest

from fixtures.dev.fixture_oracle import reference
from rek.contracts import EPS_MAX, EPS_MIN
from rek.investigator import fit, models
from rek.investigator.probes import build_bank


def f32(rows):
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float32).reshape(len(rows), -1))


def test_erf_known_values():
    z = np.array([0.0, 0.5, 1.0, -2.0, 3.5])
    expect = np.array([math.erf(v) for v in z])
    assert np.array_equal(models.erf64(z), expect)
    assert models.erf64(np.array([1.0]))[0] == pytest.approx(0.8427007929497149, abs=3e-16)


def test_closed_form_tiny():
    x = f32([[3.0, 4.0]])
    assert np.allclose(models.predict64("rms", x, 1e-6), np.array([[3.0, 4.0]]) / math.sqrt(12.5 + 1e-6))
    assert np.allclose(models.predict64("l2", x, 1e-6), np.array([[3.0, 4.0]]) / math.sqrt(25.0 + 1e-6))
    assert np.allclose(models.predict64("rms_out", x, 1e-6), np.array([[3.0, 4.0]]) / (math.sqrt(12.5) + 1e-6))
    assert np.allclose(models.predict64("layer", x, 1e-6), np.array([[-0.5, 0.5]]) / math.sqrt(0.25 + 1e-6))
    sm = models.predict64("softmax", f32([[0.0, math.log(2.0)]]))
    assert np.allclose(sm, [[1 / 3, 2 / 3]], atol=1e-7)


def test_stable_softmax_and_saturated_sigmoid():
    x = f32([[4000.0, -4000.0, 1.0, 0.0]])
    sm = models.predict64("softmax", x)
    assert np.all(np.isfinite(sm)) and sm[0, 0] == 1.0 and math.isclose(sm.sum(), 1.0)
    s = models.predict64("silu", f32([[4096.0, -4096.0, 0.0, -50.0]]))
    assert np.all(np.isfinite(s))
    assert s[0, 0] == 4096.0 and s[0, 2] == 0.0 and abs(s[0, 1]) < 1e-300 and -1e-19 < s[0, 3] < 0


def test_gelu_separation_and_near_zero_equality():
    atol, rtol = 2e-6, 2e-5
    far = f32([[2.0, -2.5, 3.0]])
    d = np.abs(models.predict64("gelu_exact", far) - models.predict64("gelu_tanh", far))
    assert np.all(d > atol + rtol * 3.0)
    near = f32([[1e-3, -1e-3, 0.0]])
    d0 = np.abs(models.predict64("gelu_exact", near) - models.predict64("gelu_tanh", near))
    assert np.all(d0 < atol)


def test_zero_denominators_protected():
    z = f32([[0.0] * 5, [2.0] * 5])
    for fam in ("rms", "layer", "l2", "rms_out"):
        out = models.predict64(fam, z, 1e-7)
        assert np.all(np.isfinite(out))
        assert np.all(out[0] == 0.0)
    assert np.all(models.predict64("layer", z, 1e-7)[1] == 0.0)
    assert np.allclose(models.predict64("softmax", z), 0.2)


def test_shifted_rows_translation():
    base = np.array([1.25, -0.5, 2.75, -1.75, 0.25], dtype=np.float32)
    x, xs = f32([base]), f32([base + 1.5])
    assert np.allclose(models.predict64("layer", x, 1e-5), models.predict64("layer", xs, 1e-5), atol=1e-6)
    assert not np.allclose(models.predict64("rms", x, 1e-5), models.predict64("rms", xs, 1e-5), atol=1e-3)
    assert np.allclose(models.predict64("softmax", x), models.predict64("softmax", xs), atol=1e-12)


def _obs(case, names):
    bank = {p.name: p for p in build_bank()}
    return [(bank[n].x, reference(case, bank[n].x)) for n in names]


@pytest.mark.parametrize("fam", ["rms", "layer", "l2", "rms_out"])
@pytest.mark.parametrize("eps", [1.05e-7, 9.9e-4])
def test_median_fit_near_both_bounds(fam, eps):
    case = {"kind": "family", "family": fam, "epsilon": eps}
    obs = _obs(case, ["mixed7", "scale_rows", "scale_rows_w31"])
    inv = fit.inversion_estimates(fam, obs)
    assert inv.size > 0 and abs(np.median(inv) / eps - 1) < 0.01
    r = fit.fit_family(fam, obs)
    assert r.ok and abs(r.estimate / eps - 1) <= 0.01
    assert r.lo <= eps <= r.hi and r.spread < 0.02
    assert EPS_MIN <= r.estimate <= EPS_MAX


def test_wrong_epsilon_fails_fit_check_but_is_masked_by_ordinary_magnitudes():
    eps = 3.71e-6
    case = {"kind": "family", "family": "rms", "epsilon": eps}
    informative = _obs(case, ["mixed7", "scale_rows"])
    assert fit.check_fit("rms", informative, eps)[0]
    ok, obj, ce = fit.check_fit("rms", informative, eps * 1.05)
    assert not ok and obj > 1 and ce["observation"] == 1
    ordinary = _obs(case, ["mixed7", "gelu_points", "wide129"])
    assert fit.check_fit("rms", ordinary, eps * 1.05)[0]


def test_grid_fit_fails_off_grid():
    case = {"kind": "family", "family": "l2", "epsilon": 6.07e-6}
    obs = _obs(case, ["mixed7", "scale_rows"])
    assert not fit.fit_family("l2", obs, mode="grid").ok
    assert fit.fit_family("l2", obs).ok
    on_grid = _obs({"kind": "family", "family": "l2", "epsilon": 1e-5}, ["mixed7", "scale_rows"])
    assert fit.fit_family("l2", on_grid, mode="grid").ok

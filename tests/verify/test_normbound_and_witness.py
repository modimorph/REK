"""Tests for the float32 normalisation bounds, the v1 near-constant failure replay and the float32 non-equivalence witnesses."""
import numpy as np
import pytest

pytest.importorskip("mpmath")

from rek.verify import normbound as nb
from rek.verify import witness as wt
from rek.verify.fp import bits_to_f32


def _subset(widths, centers):
    return [r for r in nb.adversarial_rows() if r["width"] in widths and r["center"] in centers]


def test_exact_reference_matches_float64_on_easy_row():
    x = np.array([1.0, 2.0, 4.0, -3.0], dtype=np.float32)
    y, info = nb.exact_reference(x, "layer", 1e-5)
    x64 = x.astype(np.float64)
    want = (x64 - x64.mean()) / np.sqrt(x64.var() + 1e-5)
    assert np.allclose(y, want, rtol=1e-15, atol=0)
    assert 0.0 < info["nu"] < 1.0


def test_layer_bounds_hold_and_naive_failures_are_predicted():
    res = nb.check_layer(_subset((2, 16, 128), (1.0, 4055.0)), (1e-7, 1e-3), 4095)
    assert res["naive_bound_violations"] == 0
    assert res["comp_bound_violations"] == 0
    assert res["cpu_bound_violations"] == 0
    assert res["naive_gpu_fail_rows"] > 0
    assert res["naive_gpu_fail_rows_bound_predicted"] == res["naive_gpu_fail_rows"]
    assert res["comp_gpu_fail_rows"] == 0
    assert res["cpu_tolerance_fail_rows"] == 0


def test_rms_bound_holds_without_row_condition():
    res = nb.check_rms(_subset((3, 17, 1000), (1.0, 4055.0)), (1e-7,))
    assert res["bound_violations"] == 0
    assert res["max_bound_norm_gpu"] < 0.01


def test_v1_near_constant_layer_failure_is_explained_by_the_bound():
    rep = nb.v1_failure_replay(count=300)
    assert rep["naive_fail_rows"] > 0
    assert rep["naive_fail_rows_bound_predicted"] == rep["naive_fail_rows"]
    assert rep["naive_worst_row"]["kappa"] > 1000.0
    assert rep["compensated_fail_rows"] == 0
    assert rep["compensated_max_bound_norm_gpu"] < 1.0


def test_tree_sum_matches_exact_sum_on_integers():
    x = np.arange(1, 18, dtype=np.float32)[None, :]
    assert nb.tree_sum32(x)[0, 0] == np.float32(153.0)


def test_rsqrt_and_div_differ_with_exact_witness():
    res = wt.decide_rsqrt_pair(1e-5, "bfloat16_all")
    assert res["differing_inputs"] > 0 and res["max_gap_ulps"] >= 1
    w = res["witness_in_1_2"]
    x = bits_to_f32(np.array([int(w["x_bits"], 16)], dtype=np.uint32))
    e = np.float32(1e-5)
    a, b = wt.rms_div32(x, e)[0], wt.rms_rsqrt32(x, e)[0]
    assert a != b
    assert repr(float(a)) == w["div"] and repr(float(b)) == w["rsqrt"]


def test_gelu_erf_and_erfc_forms_differ_at_witness():
    w = wt.gelu_cancellation_witness()
    assert float(w["v1_cancelling_output"]) == 0.0
    assert float(w["emitted_output"]) == float(w["erfc_output"]) < 0.0
    assert abs(float(w["erfc_output"]) / float(w["mpmath_120_digits"]) - 1.0) < 1e-6


def test_cpu_layer_worst_case_needs_a_shallow_reduction():
    w = nb.cpu_contract_worst_case()
    assert w["bound_norm_cpu_sequential_depth"] > 1.0
    assert w["bound_norm_cpu_depth_32"] < 1.0
    assert 32 < w["max_depth_certified"] < 4095

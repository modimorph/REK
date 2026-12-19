"""Tests for the float32 helpers and the exhaustive unary certificate on the 2^16 half-precision domains."""
import math

import numpy as np
import pytest

from rek.contracts import make_ir
from rek.emit.cpu import source_digest
from rek.verify.exhaustive import UNARY_FAMILIES, certify, load_emitted, merge, run_emitted, chunk_stats
from rek.verify.fp import domain_size, domain_values, f32_to_bits, ulp32, ulp_error


def test_ulp32_matches_numpy_spacing_on_normals_and_subnormals():
    vals = np.array([1.0, 1.5, 2.0, 3.0e-39, 1.0e-45, 3.0e38, 0.0], dtype=np.float32)
    got = ulp32(vals.astype(np.float64))
    want = np.spacing(np.abs(vals)).astype(np.float64)
    want[-1] = 2.0 ** -149
    assert np.array_equal(got, want)


def test_ulp_error_of_correct_rounding_is_at_most_half():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=10000) * 10.0 ** rng.uniform(-30, 30, size=10000)
    assert ulp_error(ref.astype(np.float32), ref).max() <= 0.5


def test_domains_have_expected_size_and_cover_specials():
    for d in ("float16_all", "bfloat16_all"):
        x = domain_values(d, 0, domain_size(d))
        assert x.size == 65536 and x.dtype == np.float32
        assert np.isposinf(x).sum() == 1 and np.isneginf(x).sum() == 1
    head = domain_values("float32_all", 0x7F7FFFFF, 0x7F800001)
    assert f32_to_bits(head).tolist() == [0x7F7FFFFF, 0x7F800000]


@pytest.mark.parametrize("family", UNARY_FAMILIES)
def test_loaded_source_is_the_v1_emitted_source(family):
    _, digest = load_emitted(family)
    assert digest == source_digest(make_ir(family))


def test_run_emitted_handles_partial_rows():
    mod, _ = load_emitted("silu")
    x = domain_values("float32_all", 0x3F800000, 0x3F800000 + 4096 * 3 + 5)
    out = run_emitted(mod, x)
    assert out.shape == x.shape and np.all(np.isfinite(out))


@pytest.mark.parametrize("domain", ["bfloat16_all", "float16_all"])
def test_silu_is_correctly_rounded_on_half_domains(domain):
    pytest.importorskip("mpmath")
    c = certify("silu", domain, workers=1)
    assert c["counts"]["count"] == 65536
    assert c["counts"]["ulp_gt_half"] == 0
    assert c["counts"]["nan_not_propagated"] == 0
    assert c["inf_cases"]["+inf"]["matches_limit"]
    assert c["inf_cases"]["-inf"]["output"] == "nan"


@pytest.mark.parametrize("family", ["gelu_exact", "gelu_tanh"])
def test_gelu_negative_tail_is_relatively_accurate_and_meets_v1_tolerance(family):
    pytest.importorskip("mpmath")
    c = certify(family, "bfloat16_all", workers=1)
    assert c["worst"]["ulp"]["value"] < 8.0
    assert c["counts"]["norm_cpu_fail"] == 0


@pytest.mark.parametrize("family,bits,true", [
    ("gelu_tanh", 0xC1155AC1, -1.97e-31),
    ("gelu_exact", 0xC122C6F6, -1.3234889e-23),
])
def test_gelu_tail_witness_is_not_flushed_to_zero(family, bits, true):
    mod, _ = load_emitted(family)
    x = np.array([[bits]], dtype=np.uint32).view(np.float32)
    got = float(mod.run(x)[0, 0])
    assert got != 0.0
    assert math.isclose(got, true, rel_tol=2e-2)


@pytest.mark.parametrize("family", ["gelu_exact", "gelu_tanh"])
def test_gelu_infinities_give_the_limits(family):
    mod, _ = load_emitted(family)
    out = mod.run(np.array([[-np.inf, np.inf]], dtype=np.float32))[0]
    assert out[0] == 0.0 and math.copysign(1.0, out[0]) == -1.0
    assert out[1] == np.inf


def test_merge_is_order_independent():
    mod, _ = load_emitted("gelu_tanh")
    a = chunk_stats("gelu_tanh", mod, domain_values("bfloat16_all", 0, 32768))
    b = chunk_stats("gelu_tanh", mod, domain_values("bfloat16_all", 32768, 65536))
    ab, ba = merge(a, b), merge(b, a)
    for key in ("ulp", "abs", "rel_normal", "norm_cpu", "count", "ulp_gt_1"):
        assert ab[key] == ba[key]

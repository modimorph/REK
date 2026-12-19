"""Counterexample tests for T8: alignment, empty rows, cross-head contamination, scale vs softcap, out-of-family abstention."""

import numpy as np
import pytest

from rek.attn.identify import identify
from rek.attn.reference import reference_attention
from rek.attn.spec import AttnSpec
from rek.attn.targets import _spec_target, negatives


def _neg(name):
    return next(t for t in negatives() if t.name == name)


def test_unequal_lengths_separate_alignments_but_equal_lengths_do_not():
    tl = AttnSpec(2, 2, 8, 0.35, causal="top_left")
    br = AttnSpec(2, 2, 8, 0.35, causal="bottom_right")
    rng = np.random.default_rng(0)
    q, k, v = rng.standard_normal((2, 4, 8)), rng.standard_normal((2, 4, 8)), rng.standard_normal((2, 4, 8))
    assert np.allclose(reference_attention(tl, q, k, v), reference_attention(br, q, k, v))
    k2, v2 = rng.standard_normal((2, 7, 8)), rng.standard_normal((2, 7, 8))
    assert not np.allclose(reference_attention(tl, q, k2, v2), reference_attention(br, q, k2, v2))
    for causal in ("top_left", "bottom_right"):
        t = _spec_target("t", "", 2, 2, 8, causal=causal, empty="zero")
        r = identify(t.fn, 2, 2, 8)
        assert r.spec.causal == causal
        assert r.classes["causal"] == [causal]


@pytest.mark.parametrize("empty,finite,expected", [("nan", False, "nan"), ("zero", False, "zero"),
                                                   ("nan", True, "uniform")])
def test_fully_masked_row_rule_is_identified(empty, finite, expected):
    t = _spec_target("t", "", 2, 1, 8, causal="bottom_right", empty=empty, finite_mask=finite)
    r = identify(t.fn, 2, 1, 8, max_len=4096)
    assert r.status == "identified"
    assert r.spec.empty_rows == expected
    assert r.classes["empty_rows"] == [expected]


def test_empty_row_rule_is_a_class_when_no_row_can_be_empty():
    t = _spec_target("t", "", 2, 2, 8, causal="top_left", empty="zero")
    r = identify(t.fn, 2, 2, 8)
    assert r.status == "equivalence"
    assert r.classes["empty_rows"] == ["nan", "uniform", "zero"]


def test_top_left_window_forces_an_empty_row_probe():
    t = _spec_target("t", "", 2, 2, 8, causal="top_left", window=9, empty="zero")
    r = identify(t.fn, 2, 2, 8)
    assert r.spec.window == 9 and r.spec.empty_rows == "zero"
    assert any(p["probe"] == "mask_empty_row" for p in r.probes)


@pytest.mark.parametrize("name", ["neg_cross_head", "neg_logit_cross_head"])
def test_cross_head_contamination_is_rejected(name):
    t = _neg(name)
    r = identify(t.fn, t.heads_q, t.heads_kv, t.head_dim)
    assert r.status == "abstain"
    assert r.counterexample


def test_logit_contamination_needs_the_random_verification_probe():
    t = _neg("neg_logit_cross_head")
    r = identify(t.fn, t.heads_q, t.heads_kv, t.head_dim)
    assert r.probes[-1]["probe"].startswith("verify_")
    assert "rel_err" in r.counterexample


def test_scale_and_softcap_are_distinguished():
    capped = _spec_target("c", "", 2, 2, 8, scale=0.7, softcap=6.0)
    plain = _spec_target("p", "", 2, 2, 8, scale=0.7)
    rc = identify(capped.fn, 2, 2, 8)
    rp = identify(plain.fn, 2, 2, 8)
    assert rc.spec.softcap == pytest.approx(6.0, rel=1e-3)
    assert rc.spec.scale == pytest.approx(0.7, rel=1e-4)
    assert rp.spec.softcap is None
    assert rp.spec.scale == pytest.approx(0.7, rel=1e-4)
    small = np.full((2, 1, 8), 0.01)
    big = np.full((2, 1, 8), 3.0)
    k = np.stack([np.eye(8)[:2]] * 2)
    v = np.stack([np.eye(8)[:2]] * 2)
    assert np.allclose(capped.fn(small, k, v), plain.fn(small, k, v), atol=1e-6)
    assert not np.allclose(capped.fn(big * np.eye(8)[0], k, v), plain.fn(big * np.eye(8)[0], k, v), atol=1e-3)


def test_scale_is_reported_as_unobservable_with_window_one():
    t = _spec_target("t", "", 2, 2, 8, causal="top_left", window=1, scale=0.9)
    r = identify(t.fn, 2, 2, 8)
    assert r.status == "equivalence"
    assert r.classes["scale"] == ["unobservable"]


@pytest.mark.parametrize("name", ["neg_sigmoid_norm", "neg_dropout", "neg_alibi", "neg_bf16_core", "neg_fp16_core", "neg_per_head_scale",
                                  "neg_dilated_mask", "neg_length_scaled", "neg_symmetric_window"])
def test_out_of_family_targets_abstain(name):
    t = _neg(name)
    r = identify(t.fn, t.heads_q, t.heads_kv, t.head_dim)
    assert r.status == "abstain"
    assert r.reason


def test_budget_is_enforced():
    t = _spec_target("t", "", 2, 2, 8, causal="bottom_right")
    r = identify(t.fn, 2, 2, 8, budget=3)
    assert r.status == "abstain" and "budget" in r.reason
    assert r.queries == 3


def test_every_probe_logs_its_reason():
    t = _spec_target("t", "", 4, 2, 8, causal="bottom_right", window=4, softcap=30.0)
    r = identify(t.fn, 4, 2, 8)
    assert r.queries <= 24
    assert all(p["why"] for p in r.probes)


def test_long_probe_falls_back_when_the_target_limits_length():
    t = _spec_target("t", "", 2, 2, 8, causal="bottom_right", window=300, empty="zero")

    def limited(q, k, v):
        if k.shape[1] > 4096:
            raise ValueError("sequence too long")
        return t.fn(q, k, v)

    r = identify(limited, 2, 2, 8)
    assert r.spec.window == 300
    assert [p["probe"] for p in r.probes if p["probe"].startswith("mask_long")] == ["mask_long_2x8192",
                                                                                 "mask_long_2x1024"]

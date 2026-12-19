"""Tests for the gated MLA CPU probe: absorbed vs explicit parity, causal alignment, negative controls, black-box gate probe and the JSON report."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rek import mla_probe as mp

DIMS = mp.Dims()


@pytest.mark.parametrize("mode", mp.GATE_MODES)
def test_absorbed_prefill_matches_explicit(mode):
    w = mp.make_weights(DIMS, mode, 3)
    x = mp.make_inputs(DIMS, 4)
    ref = mp.explicit_reference(x, w, mode, DIMS)["out"]
    got = mp.absorbed_prefill(x, w, mode, DIMS)["out"]
    assert got.dtype == np.float32
    assert mp.compare(got, ref)["passed"]


def test_decode_aligned_passes_and_shifted_fails():
    w = mp.make_weights(DIMS, "channel", 5)
    x = mp.make_inputs(DIMS, 6)
    ref = mp.explicit_reference(x, w, "channel", DIMS)["out"]
    assert mp.compare(mp.absorbed_decode(x, w, "channel", DIMS)["out"], ref)["passed"]
    assert not mp.compare(mp.absorbed_decode(x, w, "channel", DIMS, cache_shift=1)["out"], ref)["passed"]


def test_wrong_gate_fails():
    w = mp.make_weights(DIMS, "channel", 8)
    x = mp.make_inputs(DIMS, 9)
    ref = mp.explicit_reference(x, w, "channel", DIMS)["out"]
    assert not mp.compare(mp.absorbed_prefill(x, w, "none", DIMS)["out"], ref)["passed"]


def test_shared_key_slice_matters():
    w = mp.make_weights(DIMS, "none", 10)
    x = mp.make_inputs(DIMS, 11)
    ref = mp.explicit_reference(x, w, "none", DIMS)["out"]
    assert not mp.compare(mp.absorbed_prefill(x, w, "none", DIMS, use_shared=False)["out"], ref)["passed"]


def test_future_tokens_do_not_change_past():
    case = mp.future_invariance_case(DIMS, 12)
    assert case["passed"] and case["ok"]


@pytest.mark.parametrize("mode", mp.GATE_MODES)
def test_probe_classifies_gate_and_predicts_heldout(mode):
    case = mp.probe_case(f"t_{mode}", mode, DIMS, 20)
    assert case["inferred_gate"] == mode
    assert case["passed"] and case["ok"]


def test_probe_wrong_hypothesis_fails_heldout():
    case = mp.probe_case("t_wrong", "channel", DIMS, 20, forced_hypothesis="head", expected_pass=False)
    assert case["inferred_gate"] == "channel"
    assert not case["passed"]


def test_main_writes_report(tmp_path):
    out = tmp_path / "mla-probe.json"
    assert mp.main(out) == 0
    report = json.loads(out.read_text())
    cases = report["cases"]
    assert len(cases) >= 6
    assert len({c["name"] for c in cases}) == len(cases)
    for c in cases:
        assert isinstance(c["max_abs_error"], float)
        assert isinstance(c["passed"], bool)
        assert c["ok"]
    assert any(not c["expected_pass"] for c in cases)
    assert "No Etched" in report["execution"]

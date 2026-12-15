"""Science tests for the discovery loop on public dev fixtures: recovery, controls, ambiguity, ablations, permutation invariance, budgets and the prediction record."""
import json
from pathlib import Path

import numpy as np
import pytest

from fixtures.dev.fixture_oracle import FixtureOracle, load_cases
from rek.contracts import ELEMENT_CAP, FAMILIES, NORM_FAMILIES, PRED_STATUSES, QUERY_CAP, validate_ir
from rek.investigator import solve
from rek.investigator.ablation import judge_dev, run_ablation
from rek.investigator.probes import build_bank, build_confirmations, check_probe, public_rules
from rek.investigator.search import request_id

ROOT = Path(__file__).resolve().parents[2]
CASES = {c["case"]: c for c in load_cases()}
FIELDS = {"id", "status", "ir_or_null", "parameter_interval", "observations", "rejected_alternatives",
          "residual_summary", "budget_used", "stop_reason", "solver_hash"}


def solve_case(name, policy="active", **kw):
    o = FixtureOracle([CASES[name]])
    tid = o.list_targets()[0]
    return solve(o, tid, policy, **kw), o, tid


@pytest.fixture(scope="module")
def all_active():
    o = FixtureOracle()
    return {o.case_of(t)["case"]: solve(o, t, "active") for t in o.list_targets()}


@pytest.mark.parametrize("policy", ["active", "fixed"])
def test_all_families_recovered_off_grid_both_ranges(policy):
    o = FixtureOracle()
    fams = set()
    for tid in o.list_targets():
        case = o.case_of(tid)
        if case["kind"] != "family":
            continue
        p = solve(o, tid, policy)
        assert judge_dev(case, p), (case, p["status"], p["stop_reason"], p["ir_or_null"])
        fams.add(case["family"])
        if case["family"] in NORM_FAMILIES:
            eps = p["ir_or_null"]["parameters"]["epsilon"]
            assert abs(eps / case["epsilon"] - 1) <= 0.01
            assert type(eps) is float
    assert fams == {"rms", "layer", "l2", "rms_out", "softmax", "silu", "gelu_exact", "gelu_tanh"}
    lows = [c["epsilon"] for c in CASES.values() if c["kind"] == "family" and c.get("epsilon", 1) < 2e-7]
    highs = [c["epsilon"] for c in CASES.values() if c["kind"] == "family" and c.get("epsilon", 0) > 7e-4]
    assert len(lows) == 4 and len(highs) == 4


@pytest.mark.parametrize("name", ["ctrl_reverse", "ctrl_affine", "ctrl_square", "ctrl_gain_norm", "ctrl_corrupt_rms"])
def test_controls_abstain_with_counterexample(all_active, name):
    p = all_active[name]
    assert p["status"] == "abstained" and p["ir_or_null"] is None
    assert p["stop_reason"] == "no_family_fits"
    assert len(p["rejected_alternatives"]) == 8
    for r in p["rejected_alternatives"]:
        assert r["reason"] == "residual_mismatch" and r["counterexample"]["norm_error"] > 1
        assert r["counterexample"]["request_id"] in {o["request_id"] for o in p["observations"]}
    assert p["residual_summary"]["counterexample"] is not None


def test_wrong_output_coordinate_detected(all_active):
    p = all_active["ctrl_corrupt_rms"]
    rms = next(r for r in p["rejected_alternatives"] if r["family"] == "rms")
    ce = rms["counterexample"]
    shape = p["observations"][ce["observation"]]["shape"]
    assert (ce["row"], ce["col"]) == (0, shape[1] // 2)


def test_rms_l2_width_one_alone_ambiguous():
    width1 = [p for p in build_bank() if p.name == "width1"]
    for name in ("rms_lo", "l2_hi"):
        p, _, _ = solve_case(name, bank=width1)
        assert p["status"] == "ambiguous"
        assert set(p["residual_summary"]["surviving"]) == {"rms", "l2"}
        assert set(p["parameter_interval"]["by_family"]) == {"rms", "l2"}


def test_removing_informative_probes_leaves_ambiguity():
    keep = [p for p in build_bank() if p.name in ("mixed7", "gelu_points", "zero_const", "shift", "odd33", "wide129")]
    p, _, _ = solve_case("rms_lo_edge", bank=keep)
    assert p["status"] == "ambiguous" and "rms" in p["residual_summary"]["surviving"]
    full, _, _ = solve_case("rms_lo_edge")
    assert full["status"] == "identified"


def test_grid_baseline_fails_on_off_grid_case():
    for name in ("rms_lo", "layer_hi", "l2_lo", "rms_out_hi"):
        p, _, _ = solve_case(name, "grid")
        assert not judge_dev(CASES[name], p)
        assert solve_case(name, "fixed")[0]["status"] == "identified"


def test_permuted_target_ids_preserve_outcomes():
    a, b = FixtureOracle(seed=0), FixtureOracle(seed=7, shuffle=True)
    assert a.list_targets() != b.list_targets()

    def outcomes(o):
        res = {}
        for t in o.list_targets():
            p = solve(o, t, "active")
            res[o.case_of(t)["case"]] = (p["status"], json.dumps(p["ir_or_null"], sort_keys=True), p["stop_reason"],
                                         [x["input_sha256"] for x in p["observations"]],
                                         [x["output_sha256"] for x in p["observations"]])
        return res
    assert outcomes(a) == outcomes(b)


def test_prediction_record_shape(all_active):
    for name, p in all_active.items():
        assert set(p) == FIELDS
        assert p["status"] in PRED_STATUSES
        assert len(p["solver_hash"]) == 64
        assert p["budget_used"]["queries"] <= QUERY_CAP and p["budget_used"]["elements"] <= ELEMENT_CAP
        assert p["budget_used"]["seconds"] < 30
        for ob in p["observations"]:
            assert set(ob) >= {"request_id", "input_sha256", "output_sha256", "shape"}
        if p["status"] == "identified":
            validate_ir(p["ir_or_null"])
            assert [c["pass"] for c in p["residual_summary"]["confirmations"][-2:]] == [True, True]
            roles = [o["role"] for o in p["observations"]]
            assert roles.count("confirm") >= 2
            names = [o["probe"] for o in p["observations"] if o["role"] == "confirm"]
            assert len(set(names)) == len(names)


def test_request_ids_deterministic_and_repeatable():
    p1, _, tid = solve_case("silu")
    p2, _, tid2 = solve_case("silu")
    assert tid == tid2
    assert [o["request_id"] for o in p1["observations"]] == [request_id(tid, i) for i in range(len(p1["observations"]))]
    strip = lambda p: {k: v for k, v in p.items() if k != "budget_used"}
    assert strip(p1) == strip(p2)


def test_client_side_caps_and_oracle_denial():
    p, o, tid = solve_case("rms_lo", query_cap=3)
    assert p["budget_used"]["queries"] <= 3 and o.usage(tid)["queries"] <= 3 and p["status"] != "identified"
    o = FixtureOracle([CASES["rms_lo"]], query_cap=3)
    p = solve(o, o.list_targets()[0])
    assert p["status"] == "abstained" and p["stop_reason"].startswith("oracle_budget_exhausted")
    p, _, _ = solve_case("rms_lo", element_cap=100)
    assert p["status"] != "identified" and p["budget_used"]["elements"] <= 100
    p, _, _ = solve_case("rms_lo", seconds_cap=0.0)
    assert p["status"] == "timeout"


class BadClient:
    def __init__(self, mode):
        self.mode = mode

    def query(self, tid, x, rid):
        if self.mode == "shape":
            return np.zeros((1, 1), dtype=np.float32)
        if self.mode == "nan":
            return np.full(x.shape, np.nan, dtype=np.float32)
        err = RuntimeError("x")
        err.code = "integrity"
        raise err


@pytest.mark.parametrize("mode", ["shape", "nan", "integrity"])
def test_invalid_response(mode):
    p = solve(BadClient(mode), "t0")
    assert p["status"] == "invalid_response" and p["ir_or_null"] is None


def test_probe_bank_contract_and_seed_independence():
    bank, conf = build_bank(0), build_confirmations(0)
    for p in bank + conf:
        check_probe(p)
        assert p.x.dtype == np.float32 and p.x.flags["C_CONTIGUOUS"]
    assert len({p.name for p in conf}) == len(conf) >= 2
    assert all(np.array_equal(a.x, b.x) for a, b in zip(bank, build_bank(0)))
    assert sum(p.elements for p in bank + conf) < ELEMENT_CAP
    widths = {p.shape[1] for p in bank}
    assert 1 in widths and len({w for w in widths if w > 1 and w % 2 == 1}) >= 3


def test_public_protocol_file_matches_code_and_has_no_answers():
    disk = json.loads((ROOT / "protocols/v1/investigator_public.json").read_text())
    assert disk == json.loads(json.dumps(public_rules(0)))
    text = (ROOT / "protocols/v1/investigator_public.json").read_text()
    for c in CASES.values():
        if c["case"] not in FAMILIES:
            assert c["case"] not in text
        if "epsilon" in c:
            assert repr(c["epsilon"]) not in text


def test_ablation_helper_runs():
    res = run_ablation(seed=0)
    pols = res["policies"]
    assert pols["active"]["successes"] == pols["active"]["total"]
    assert pols["fixed"]["successes"] == pols["fixed"]["total"]
    assert pols["grid"]["successes"] < pols["fixed"]["successes"]
    assert all(v["false_accepts"] == 0 for v in pols.values())

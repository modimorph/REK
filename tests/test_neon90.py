"""Tests for REK-90 (src/rek/neon90.py): numerical parity, negative controls, malformed inputs,
determinism, anti-leakage boundaries, bounded optimization search history, paired timing, and CLI JSON."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rek import mla_probe as mp
from rek import neon90 as n90
from rek.contracts import ContractError, canonical_json, compare, framed_digest, record_digest


def _small_prefill(gate_mode: str = "channel") -> n90.MlaWorkload:
    return n90.MlaWorkload("test_prefill", "prefill", gate_mode, 0, 24, 16, 4, 24, 6, 4, 6)


def _small_decode(gate_mode: str = "channel") -> n90.MlaWorkload:
    return n90.MlaWorkload("test_decode", "decode", gate_mode, 32, 2, 16, 4, 24, 6, 4, 6)


@pytest.mark.parametrize("gate_mode", n90.GATE_MODES)
def test_explicit_reference_matches_mla_probe_baseline(gate_mode: str) -> None:
    dims = mp.Dims()
    w = n90.MlaWorkload(
        name=f"parity_{gate_mode}",
        mode="prefill",
        gate_mode=gate_mode,
        prefix_tokens=0,
        query_tokens=dims.tokens,
        model=dims.model,
        heads=dims.heads,
        latent=dims.latent,
        content=dims.content,
        shared=dims.shared,
        value=dims.value,
    )
    weights = mp.make_weights(dims, gate_mode, seed=17)
    x = mp.make_inputs(dims, seed=19).astype(np.float32)
    ref_baseline = mp.explicit_reference(x, weights, gate_mode, dims)["out"]
    ref_neon = n90.explicit_reference(x, weights, w)["out"]
    assert np.allclose(ref_neon, ref_baseline, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("gate_mode", n90.GATE_MODES)
@pytest.mark.parametrize("kind", ["prefill", "decode"])
def test_all_valid_latent_and_expanded_schedules_pass_rek_contracts_compare(gate_mode: str, kind: str) -> None:
    w = _small_prefill(gate_mode) if kind == "prefill" else _small_decode(gate_mode)
    weights64 = n90.make_weights(w, seed=101)
    weights32 = n90.cast_weights(weights64, np.float32)
    x_full = n90.make_sequence_input(w, seed=202)
    inp = n90.build_runtime_input(x_full, weights32, w)
    ref64 = n90.explicit_reference(x_full, weights64, w)["out"]

    valid_specs = [s for s in n90.CANDIDATE_SCHEDULES if not s.is_negative_control]
    assert any(s.family == "latent" for s in valid_specs)
    assert any(s.family == "expanded" for s in valid_specs)

    for spec in valid_specs:
        fn, prep_ms = n90.prepare_schedule(spec.name, weights32, w)
        assert prep_ms >= 0.0
        res = n90.validate_schedule_output(fn, inp, ref64, w)
        assert res["pass"], f"{spec.name} failed on {kind}/{gate_mode}: {res}"
        assert res["input_unchanged"]
        assert res["path"] == "cpu"
        assert res["atol"] == 2e-6 and res["rtol"] == 2e-5


@pytest.mark.parametrize("kind", ["prefill", "decode"])
def test_negative_control_schedules_fail_compare(kind: str) -> None:
    w = _small_prefill("channel") if kind == "prefill" else _small_decode("channel")
    weights64 = n90.make_weights(w, seed=303)
    weights32 = n90.cast_weights(weights64, np.float32)
    x_full = n90.make_sequence_input(w, seed=404)
    inp = n90.build_runtime_input(x_full, weights32, w)
    ref64 = n90.explicit_reference(x_full, weights64, w)["out"]

    controls = [s for s in n90.CANDIDATE_SCHEDULES if s.is_negative_control]
    assert len(controls) >= 2
    for spec in controls:
        fn, _ = n90.prepare_schedule(spec.name, weights32, w)
        res = n90.validate_schedule_output(fn, inp, ref64, w)
        assert not res["pass"], f"negative control {spec.name} unexpectedly passed on {kind}"
        assert res["reason"] == "numeric_mismatch"


def test_causal_future_invariance_and_shift_control_leakage() -> None:
    w = _small_prefill("channel")
    weights64 = n90.make_weights(w, seed=505)
    weights32 = n90.cast_weights(weights64, np.float32)
    x = n90.make_sequence_input(w, seed=506)
    cut = w.query_tokens // 2
    x_pert = x.copy()
    x_pert[cut + 1 :] += 3.0 * n90.make_sequence_input(w, seed=507)[cut + 1 :]

    inp_orig = n90.build_runtime_input(x, weights32, w)
    inp_pert = n90.build_runtime_input(x_pert, weights32, w)
    ref_prefix = n90.explicit_reference(x, weights64, w)["out"][: cut + 1]

    for spec in n90.CANDIDATE_SCHEDULES:
        if spec.is_negative_control:
            continue
        fn, _ = n90.prepare_schedule(spec.name, weights32, w)
        got_prefix = fn(inp_pert)[: cut + 1]
        assert compare(ref_prefix, got_prefix, path="cpu")["pass"], f"{spec.name} violated causality"

    bad_fn, _ = n90.prepare_schedule("control_wrong_causal_shift", weights32, w)
    bad_prefix = bad_fn(inp_pert)[: cut + 1]
    assert not compare(ref_prefix, bad_prefix, path="cpu")["pass"]


def test_malformed_inputs_and_configs_rejected() -> None:
    with pytest.raises(ContractError):
        n90.MlaWorkload("", "prefill", "channel", 0, 8, 16, 2, 8, 4, 2, 4)
    with pytest.raises(ContractError):
        n90.MlaWorkload("bad_mode", "hybrid", "channel", 0, 8, 16, 2, 8, 4, 2, 4)
    with pytest.raises(ContractError):
        n90.MlaWorkload("bad_gate", "prefill", "token", 0, 8, 16, 2, 8, 4, 2, 4)
    with pytest.raises(ContractError):
        n90.MlaWorkload("prefill_with_prefix", "prefill", "channel", 4, 8, 16, 2, 8, 4, 2, 4)
    with pytest.raises(ContractError):
        n90.MlaWorkload("decode_no_prefix", "decode", "channel", 0, 1, 16, 2, 8, 4, 2, 4)
    with pytest.raises(ContractError):
        n90.MlaWorkload("bool_dim", "prefill", "channel", 0, True, 16, 2, 8, 4, 2, 4)  # type: ignore[arg-type]

    w = _small_prefill("channel")
    weights64 = n90.make_weights(w, seed=7)
    x = n90.make_sequence_input(w, seed=8)

    # Non-finite input
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(ContractError):
        n90.explicit_reference(x_nan, weights64, w)

    # Out-of-bounds input
    x_big = x.copy()
    x_big[0, 0] = 5000.0
    with pytest.raises(ContractError):
        n90.explicit_reference(x_big, weights64, w)

    # Wrong shape input
    with pytest.raises(ContractError):
        n90.explicit_reference(x[:, :-1], weights64, w)

    # Missing weight key
    bad_w = dict(weights64)
    del bad_w["wks"]
    with pytest.raises(ContractError):
        n90.validate_weights(bad_w, w)

    # Unknown schedule
    with pytest.raises(ContractError):
        n90.prepare_schedule("nonexistent_schedule", n90.cast_weights(weights64, np.float32), w)

    # Invalid experiment parameters
    with pytest.raises(ContractError):
        n90.run_experiment(eval_pairs=3)
    with pytest.raises(ContractError):
        n90.run_experiment(seed=-1)
    with pytest.raises(ContractError):
        n90.run_experiment(target_block_ms=float("nan"))


def test_deterministic_behavior_and_evidence_digests() -> None:
    p1 = n90.run_probe_discovery_suite(base_seed=12345)
    p2 = n90.run_probe_discovery_suite(base_seed=12345)
    p3 = n90.run_probe_discovery_suite(base_seed=54321)

    assert p1 == p2
    assert [c["evidence_digest"] for c in p1["cases"]] == [c["evidence_digest"] for c in p2["cases"]]
    assert p1["cases"][0]["evidence_digest"] != p3["cases"][0]["evidence_digest"]

    for c in p1["cases"]:
        assert record_digest("rek.neon90.probe_case", c, exclude="evidence_digest") == c["evidence_digest"]


def test_probe_discovery_anti_leakage_and_negative_control() -> None:
    w = _small_prefill("channel")
    weights = n90.make_weights(w, seed=77)
    oracle = n90.GateOracle(weights, w)
    probes = [n90.make_sequence_input(w, seed=80 + i) for i in range(3)]

    # Anti-leakage: passing weights containing hidden wg must be rejected
    with pytest.raises(ContractError, match="anti-leakage"):
        n90.discover_gate_from_probes(oracle, weights, w, probes)

    suite = n90.run_probe_discovery_suite(base_seed=999)
    assert suite["all_ok"]
    assert suite["positive_passed"] == 3
    assert suite["negative_controls_rejected"] == 1
    assert suite["visibility_declaration"]["access_level"] == "O2_partial_weights_blackbox_gate"
    for case in suite["cases"]:
        assert case["inputs_disjoint"]
        assert case["oracle_only_saw_probes"]
        assert case["classification_ok"]
        if case["expected_pass"]:
            assert case["compare"]["pass"]
        else:
            assert not case["compare"]["pass"]


def test_anti_leakage_disjoint_dev_and_fresh_shapes_enforced() -> None:
    dev_sigs = {n90.shape_signature(w) for w in n90.default_dev_workloads()}
    fresh_sigs = {n90.shape_signature(w) for w in n90.default_fresh_workloads()}
    assert dev_sigs.isdisjoint(fresh_sigs)

    # Injecting a dev shape into fresh workloads must be rejected before running
    devs = n90.default_dev_workloads()[:2]
    leaked_fresh = [devs[0], *n90.default_fresh_workloads()[:3]]
    with pytest.raises(ContractError, match="anti-leakage"):
        n90.run_experiment(
            seed=42,
            eval_pairs=4,
            search_pairs=4,
            warmup=1,
            target_block_ms=0.2,
            bootstrap_samples=100,
            dev_workloads=devs,
            fresh_workloads=leaked_fresh,
        )


def test_bounded_search_retains_losers_and_failures_and_freezes_policy() -> None:
    devs = [_small_prefill("channel"), _small_decode("head")]
    history: list[dict] = []
    search = n90.run_bounded_optimization_search(
        dev_workloads=devs,
        base_seed=314,
        search_pairs=4,
        warmup=1,
        target_block_ms=0.2,
        bootstrap_samples=100,
        history=history,
    )
    n_cands = len(n90.CANDIDATE_SCHEDULES)
    assert search["search_budget"]["total_trials_executed"] == len(devs) * n_cands
    assert len(history) == len(devs) * n_cands
    assert search["negative_controls_retained"]["all_rejected"]
    assert search["negative_controls_retained"]["total"] == len(devs) * 2

    outcomes = {c["outcome"] for r in search["dev_results"] for c in r["candidates"]}
    assert "winner" in outcomes
    assert "loser_slower" in outcomes
    assert "rejected_negative_control" in outcomes

    policy = search["frozen_policy"]
    assert policy["frozen_before_fresh_eval"]
    assert record_digest("rek.neon90.policy", policy, exclude="policy_digest") == policy["policy_digest"]
    for mode in ("prefill", "decode"):
        chosen = policy["selected_by_mode"][mode]
        assert not n90.SCHEDULE_MAP[chosen].is_negative_control
    for r in search["dev_results"]:
        assert r["input_digests"]["validation_timing_disjoint"]


def test_paired_timing_detects_known_speed_ratio_and_variance() -> None:
    w = _small_decode("none")
    weights64 = n90.make_weights(w, seed=55)
    weights32 = n90.cast_weights(weights64, np.float32)
    x = n90.make_sequence_input(w, seed=56)
    inp = n90.build_runtime_input(x, weights32, w)
    ref64 = n90.explicit_reference(x, weights64, w)["out"]

    fast_fn, _ = n90.prepare_schedule("latent_fused_2d_gemm", weights32, w)

    def slow_fn(x_in: n90.PreparedInput) -> np.ndarray:
        out = fast_fn(x_in)
        t_end = time.perf_counter() + 0.0005
        while time.perf_counter() < t_end:
            pass
        return out

    res = n90.run_paired_timing(
        baseline_fn=slow_fn,
        candidate_fn=fast_fn,
        timing_inp=inp,
        ref64_timing=ref64,
        w=w,
        n_pairs=10,
        warmup=2,
        target_block_ms=0.6,
        seed=888,
        bootstrap_samples=200,
    )
    assert res["timing_correctness_ok"]
    assert res["paired_analysis"]["order_counts"] == {"AB": 5, "BA": 5}
    assert res["paired_analysis"]["median_ratio"] > 1.5
    assert res["paired_analysis"]["verdict"] == "faster_in_session"
    assert res["candidate_stats"]["variance_us2"] >= 0.0
    assert res["baseline_stats"]["median_us"] > res["candidate_stats"]["median_us"]


def test_end_to_end_experiment_separate_scoring_and_honest_claims() -> None:
    devs = [
        n90.MlaWorkload("d_pre", "prefill", "channel", 0, 64, 32, 4, 48, 8, 4, 8),
        n90.MlaWorkload("d_dec", "decode", "head", 96, 1, 32, 4, 48, 8, 4, 8),
    ]
    freshes = [
        n90.MlaWorkload("f_pre1", "prefill", "channel", 0, 80, 32, 4, 48, 8, 4, 8),
        n90.MlaWorkload("f_pre2", "prefill", "none", 0, 96, 40, 4, 64, 8, 4, 8),
        n90.MlaWorkload("f_dec1", "decode", "channel", 128, 1, 32, 4, 48, 8, 4, 8),
        n90.MlaWorkload("f_dec2", "decode", "head", 160, 2, 40, 4, 64, 8, 4, 8),
    ]
    rep = n90.run_experiment(
        seed=2026,
        eval_pairs=6,
        search_pairs=4,
        warmup=2,
        target_block_ms=0.3,
        bootstrap_samples=150,
        dev_workloads=devs,
        fresh_workloads=freshes,
    )
    assert rep["schema"] == n90.SCHEMA
    assert len(rep["cases"]) == 4
    assert rep["probe_discovery"]["all_ok"]
    assert rep["summary"]["all_negative_controls_rejected"]
    assert rep["summary"]["rek_selected"]["correctness_passed"] == 4
    assert rep["summary"]["frozen_standalone"]["correctness_passed"] == 4
    assert rep["summary"]["claims"]["gpu_or_etched_performance_claimed"] is False
    assert rep["summary"]["claims"]["agent_impact_claimed"] is False
    assert any("Etched" in lim and "GPU" in lim for lim in rep["limitations"])
    assert record_digest("rek.neon90.report", rep, exclude="evidence") == rep["evidence"]["report_digest"]
    assert framed_digest("rek.neon90.cases", [canonical_json(rep["cases"])]) == rep["evidence"]["cases_digest"]
    assert framed_digest("rek.neon90.history", [canonical_json(rep["experiment_history"])]) == rep["evidence"]["history_digest"]
    assert framed_digest("rek.neon90.probe", [canonical_json(rep["probe_discovery"])]) == rep["evidence"]["probe_discovery_digest"]
    for h in rep["experiment_history"]:
        assert record_digest("rek.neon90.trial", h, exclude="evidence_digest") == h["evidence_digest"]
    for r in rep["optimization_search"]["dev_results"]:
        for cand in r["candidates"]:
            assert record_digest("rek.neon90.trial", cand, exclude="evidence_digest") == cand["evidence_digest"]
    assert len(rep["summary"]["single_schedule_ablation"]) == len(
        [s for s in n90.CANDIDATE_SCHEDULES if not s.is_negative_control]
    )
    for c in rep["cases"]:
        assert c["input_digests"]["validation_timing_disjoint"]
        assert c["negative_controls_rejected"]
        assert "correctness_pass" in c["scores"]["rek_selected"]
        assert "throughput_ge_90pct_pass" in c["scores"]["rek_selected"]
        assert "correctness_pass" in c["scores"]["frozen_standalone"]
        assert "throughput_ge_90pct_pass" in c["scores"]["frozen_standalone"]
        assert record_digest("rek.neon90.case", c, exclude="evidence_digest") == c["evidence_digest"]


def test_cli_stdout_only_valid_json_and_malformed_cli_exit() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rek.neon90",
            "--seed",
            "11",
            "--pairs",
            "4",
            "--search-pairs",
            "4",
            "--warmup",
            "1",
            "--target-block-ms",
            "0.25",
            "--bootstrap-samples",
            "100",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    assert isinstance(data["cases"], list) and len(data["cases"]) >= 4
    assert data["schema"] == n90.SCHEMA

    bad = subprocess.run(
        [sys.executable, "-m", "rek.neon90", "--pairs", "3"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad.returncode == 2
    err = json.loads(bad.stdout)
    assert err["error"] == "contract_error"

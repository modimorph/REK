"""CPU-only tests for the v2 timing analysis: view summaries, speed-of-light percentages and trace windows."""
import random

import numpy as np
import pytest

from rek.evaluation.timing_v2 import pct_sol, summarize_session, window_stats


def pairs(ratio, reps, base_ms=5.0, n=30, seed=1):
    orders = ["AB"] * (n // 2) + ["BA"] * (n // 2)
    random.Random(seed).shuffle(orders)
    rng = np.random.default_rng(seed)
    return [
        {"pair": i, "order": o, "reps": reps, "baseline_ms": base_ms * (1 + 0.01 * rng.standard_normal()), "candidate_ms": base_ms / ratio * (1 + 0.01 * rng.standard_normal())}
        for i, o in enumerate(orders)
    ]


def launch(ratio):
    ok = {"pass": True}
    return {"pairs": pairs(ratio, 100), "calibration": {"reps": 100}, "timer_limited": False, "input_unchanged": True, "verify_before": {"candidate": ok, "baseline": ok}, "verify_after": {"candidate": ok, "baseline": ok}}


def shape_rec(graph_ratio_eager, graph_ratio_compiled):
    ok = {"pass": True}
    kern = lambda m: {"kernel_sum_us": {"median": m, "p10": m, "p90": m}, "kernels_per_call": 1, "kernel_names": ["k"]}
    return {
        "shape": [64, 4096], "sol_us": 2.08,
        "launch_eager": launch(2.8), "launch_compiled": launch(2.9),
        "graph_eager": {"pairs": pairs(graph_ratio_eager, 500), "calibration": {"reps": 500}, "timer_limited": False},
        "graph_compiled": {"pairs": pairs(graph_ratio_compiled, 500), "calibration": {"reps": 500}, "timer_limited": False},
        "verify_after_graphs": {"candidate": ok, "eager": ok, "compiled": ok},
        "kernels_eager": kern(8.0), "kernels_compiled": kern(2.0), "kernels_candidate": kern(2.5),
        "compile_first_call_s": 2.0, "compile_correct": ok,
    }


def test_views_and_verdicts():
    res = summarize_session({"job_id": "x", "status": "ok", "kernel_proof": True, "contamination_v1_rule": False, "shapes": [shape_rec(3.0, 0.8)]})
    views = res["shapes"][0]["views"]
    assert views["launch_eager"]["verdict"] == "faster_in_session"
    assert views["graph_eager"]["verdict"] == "faster_in_session"
    assert views["graph_compiled"]["verdict"] == "slower_in_session"
    assert res["shapes"][0]["kernel_sums"]["ratio_eager_over_candidate"] == pytest.approx(3.2)


def test_contamination_blocks_faster_verdict():
    res = summarize_session({"job_id": "x", "status": "ok", "kernel_proof": True, "contamination_v1_rule": True, "shapes": [shape_rec(3.0, 3.0)]})
    assert res["shapes"][0]["views"]["launch_eager"]["verdict"] == "inconclusive"


def test_missing_kernel_proof_is_insufficient():
    res = summarize_session({"job_id": "x", "status": "ok", "kernel_proof": False, "contamination_v1_rule": False, "shapes": [shape_rec(3.0, 3.0)]})
    assert res["shapes"][0]["views"]["graph_eager"]["verdict"] == "insufficient"


def test_pct_sol_and_window():
    assert pct_sol(2.0, 4.0) == 50.0
    assert pct_sol(2.0, None) is None
    t = np.arange(0, 10, 0.1)
    u = np.where(t > 5, 12.0, 0.0)
    w = window_stats(t, u, 4.0, 6.0)
    assert w["max"] == 12.0 and w["n"] == 20

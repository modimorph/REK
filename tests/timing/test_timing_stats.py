"""CPU-only tests for the paired timing statistics and verdict rules."""
import random

import numpy as np
import pytest

from rek.evaluation.timing_stats import analyze_bench, analyze_shape, bootstrap_median_interval


def make_pairs(ratio, n=30, noise=0.01, seed=0, reps=100, base_ms=5.0):
    rng = np.random.default_rng(seed)
    orders = ["AB"] * (n // 2) + ["BA"] * (n // 2)
    random.Random(seed).shuffle(orders)
    pairs = []
    for i, order in enumerate(orders):
        b = base_ms * (1 + noise * rng.standard_normal())
        c = base_ms / ratio * (1 + noise * rng.standard_normal())
        pairs.append({"pair": i, "order": order, "reps": reps, "baseline_ms": b, "candidate_ms": c})
    return pairs


def test_known_ratio_recovered():
    res = analyze_shape(make_pairs(2.0), correctness_ok=True)
    assert res["verdict"] == "faster_in_session"
    assert abs(res["median_ratio"] - 2.0) < 0.05
    lo, hi = res["ci95"]
    assert lo < 2.0 < hi and lo > 1.9
    assert res["methods"]["baseline"]["median_us"] == pytest.approx(50.0, rel=0.05)
    assert res["methods"]["candidate"]["median_us"] == pytest.approx(25.0, rel=0.05)


def test_known_slower_ratio():
    assert analyze_shape(make_pairs(0.5), correctness_ok=True)["verdict"] == "slower_in_session"


def test_swapped_order_uses_labels_not_positions():
    pairs = make_pairs(1.5)
    swapped = [{**p, "order": "BA" if p["order"] == "AB" else "AB"} for p in pairs]
    a = analyze_shape(pairs, True)
    b = analyze_shape(swapped, True)
    assert a["median_ratio"] == b["median_ratio"]
    assert a["ci95"] == b["ci95"]
    assert b["verdict"] == "faster_in_session"


def test_missing_block_is_insufficient():
    pairs = make_pairs(2.0)
    del pairs[7]["candidate_ms"]
    res = analyze_shape(pairs, True)
    assert res["verdict"] == "insufficient"
    assert res["valid_pairs"] == 29


def test_dropped_pair_is_insufficient():
    res = analyze_shape(make_pairs(2.0)[:29], True)
    assert res["verdict"] == "insufficient"


def test_unbalanced_order_is_insufficient():
    pairs = [{**p, "order": "AB"} for p in make_pairs(2.0)]
    assert analyze_shape(pairs, True)["reason"] == "order_not_balanced"


def test_interval_crossing_one_is_inconclusive():
    res = analyze_shape(make_pairs(1.0, noise=0.05), True)
    lo, hi = res["ci95"]
    assert lo < 1.0 < hi
    assert res["verdict"] == "inconclusive"


def test_contamination_blocks_faster():
    res = analyze_shape(make_pairs(2.0), True, contamination=True)
    assert res["ci95"][0] > 1.05
    assert res["verdict"] == "inconclusive"
    assert "contamination" in res["flags"]


def test_timer_limited_blocks_faster():
    assert analyze_shape(make_pairs(2.0), True, timer_limited=True)["verdict"] == "inconclusive"


def test_correctness_failure_is_insufficient():
    assert analyze_shape(make_pairs(2.0), False)["verdict"] == "insufficient"


def test_nonfinite_block_invalid():
    pairs = make_pairs(2.0)
    pairs[3]["baseline_ms"] = float("nan")
    assert analyze_shape(pairs, True)["verdict"] == "insufficient"


def test_bootstrap_is_seeded():
    r = np.linspace(0.9, 1.3, 30)
    assert bootstrap_median_interval(r, seed=5) == bootstrap_median_interval(r, seed=5)


def test_analyze_bench_requires_kernel_proof():
    ok = {"pass": True}
    rec = {"shape": [1, 1024], "pairs": make_pairs(2.0), "input_unchanged": True, "timer_limited": False,
           "verify_before": {"candidate": ok, "baseline": ok}, "verify_after": {"candidate": ok, "baseline": ok}}
    good = analyze_bench({"kernel_proof": True, "contamination": False, "shapes": [rec]})
    bad = analyze_bench({"kernel_proof": False, "contamination": False, "shapes": [rec]})
    assert good["shapes"][0]["verdict"] == "faster_in_session"
    assert bad["shapes"][0]["verdict"] == "insufficient"

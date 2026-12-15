"""Paired-block timing statistics for REK (SPEC 13.2): per-method percentiles, paired baseline/candidate ratios, seeded bootstrap interval of the median ratio and the session verdict."""
from __future__ import annotations

import math

import numpy as np

REQUIRED_PAIRS = 30
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261216
THRESHOLD = 1.05
VERDICTS = ("faster_in_session", "slower_in_session", "inconclusive", "insufficient")


def _block_us(pair: dict, label: str) -> float | None:
    ms = pair.get(f"{label}_ms")
    reps = pair.get("reps")
    if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isfinite(ms) or ms <= 0:
        return None
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        return None
    return 1000.0 * float(ms) / reps


def per_call_us(pairs: list[dict]) -> dict:
    out = {}
    for label in ("baseline", "candidate"):
        vals = [v for v in (_block_us(p, label) for p in pairs) if v is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[label] = {
                "n_blocks": len(vals),
                "median_us": float(np.median(arr)),
                "p10_us": float(np.percentile(arr, 10)),
                "p90_us": float(np.percentile(arr, 90)),
            }
        else:
            out[label] = {"n_blocks": 0}
    return out


def paired_ratios(pairs: list[dict]) -> tuple[np.ndarray, int]:
    ratios = []
    invalid = 0
    for p in pairs:
        b = _block_us(p, "baseline")
        c = _block_us(p, "candidate")
        if b is None or c is None or p.get("order") not in ("AB", "BA"):
            invalid += 1
            continue
        ratios.append(b / c)
    return np.asarray(ratios, dtype=np.float64), invalid


def bootstrap_median_interval(ratios: np.ndarray, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    if ratios.size == 0:
        raise ValueError("no ratios")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ratios.size, size=(samples, ratios.size))
    medians = np.median(ratios[idx], axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return float(lo), float(hi)


def analyze_shape(
    pairs: list[dict],
    correctness_ok: bool,
    contamination: bool = False,
    timer_limited: bool = False,
    required_pairs: int = REQUIRED_PAIRS,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    flags = [name for name, on in (("contamination", contamination), ("timer_limited", timer_limited)) if on]
    ratios, invalid = paired_ratios(pairs)
    orders = [p.get("order") for p in pairs]
    out: dict = {
        "methods": per_call_us(pairs),
        "valid_pairs": int(ratios.size),
        "invalid_pairs": invalid,
        "required_pairs": required_pairs,
        "order_counts": {"AB": orders.count("AB"), "BA": orders.count("BA")},
        "flags": flags,
        "correctness_ok": bool(correctness_ok),
        "bootstrap": {"samples": samples, "seed": seed},
        "threshold": THRESHOLD,
    }
    if ratios.size:
        out["median_ratio"] = float(np.median(ratios))
        lo, hi = bootstrap_median_interval(ratios, samples, seed)
        out["ci95"] = [lo, hi]
    if not correctness_ok:
        return {**out, "verdict": "insufficient", "reason": "correctness_gate_failed"}
    if ratios.size < required_pairs or invalid:
        return {**out, "verdict": "insufficient", "reason": f"{ratios.size} of {required_pairs} valid pairs"}
    half = required_pairs // 2
    if out["order_counts"] != {"AB": half, "BA": half}:
        return {**out, "verdict": "insufficient", "reason": "order_not_balanced"}
    lo, hi = out["ci95"]
    if lo > THRESHOLD and not flags:
        return {**out, "verdict": "faster_in_session", "reason": "ci_lower_above_threshold"}
    if hi < 1.0 / THRESHOLD:
        return {**out, "verdict": "slower_in_session", "reason": "ci_upper_below_inverse_threshold"}
    if lo > THRESHOLD and flags:
        return {**out, "verdict": "inconclusive", "reason": "flags_active:" + ",".join(flags)}
    return {**out, "verdict": "inconclusive", "reason": "interval_within_threshold_band"}


def analyze_bench(records: dict) -> dict:
    shapes = []
    kernel_proof = bool(records.get("kernel_proof"))
    contamination = bool(records.get("contamination"))
    for rec in records.get("shapes", []):
        vb, va = rec.get("verify_before", {}), rec.get("verify_after", {})
        ok = kernel_proof and bool(rec.get("input_unchanged")) and all(
            d.get(k, {}).get("pass") is True for d in (vb, va) for k in ("candidate", "baseline")
        )
        res = analyze_shape(rec.get("pairs", []), ok, contamination, bool(rec.get("timer_limited")))
        res["shape"] = rec.get("shape")
        res["reps"] = rec.get("calibration", {}).get("reps")
        res["cold_first_call_candidate_s"] = rec.get("cold_first_call_candidate_s")
        shapes.append(res)
    return {
        "baseline": records.get("baseline_name"),
        "candidate": records.get("candidate_name"),
        "kernel_proof": kernel_proof,
        "contamination": contamination,
        "shapes": shapes,
    }

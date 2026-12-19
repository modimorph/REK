"""Summarises T3d sessions: correctness, paired launch-inclusive and CUDA-graph verdicts with bootstrap intervals, kernel sums and percent of speed of light for the fused residual RMSNorm kernel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from rek.evaluation.timing_stats import analyze_shape

BASES = ("eager", "compiled", "frms")


def all_pass(d: dict) -> bool:
    return all(d[k].get("pass") is True for k in ("out", "residual"))


def summarize(result: dict) -> dict:
    cont = bool(result.get("contamination_v1_rule"))
    out = {"job_id": result["job_id"], "variant": result["variant"], "contamination": cont, "kernel_proof": result["kernel_proof"], "gpu_before": {k: result["gpu_state_before"].get(k) for k in ("utilization.gpu", "clocks.sm", "temperature.gpu", "clocks_throttle_reasons.active")}, "gpu_after": {k: result["gpu_state_after"].get(k) for k in ("clocks.sm", "temperature.gpu", "clocks_throttle_reasons.active")}, "shapes": []}
    for s in result["shapes"]:
        correct = {k: all_pass(v) for k, v in s["correct_before"].items()}
        correct_after = {k: all_pass(v) for k, v in s["correct_after"].items()}
        maxn = {k: max(v[o]["max_norm_error"] for o in ("out", "residual")) for k, v in s["correct_before"].items()}
        rec = {"shape": s["shape"], "in_envelope": s["in_envelope"], "unpatched_run": s.get("unpatched_run"), "geometry": s["geometry"], "sol_us": s["sol_us"], "correct_before": correct, "correct_after": correct_after, "max_norm_error": maxn, "inputs_unchanged": s["inputs_unchanged"], "views": {}, "kernel_sums": {}}
        for base in BASES:
            for view, key in (("launch", f"launch_{base}"), ("graph", f"graph_{base}")):
                ok = result["kernel_proof"] and correct["candidate"] and correct[base] and correct_after["candidate"] and correct_after[base] and s["inputs_unchanged"]
                a = analyze_shape(s[key]["pairs"], ok, cont, bool(s[key].get("timer_limited")))
                rec["views"][f"{view}_{base}"] = {"verdict": a["verdict"], "ratio_median": a.get("median_ratio"), "ci95": a.get("ci95"), "reason": a.get("reason"), "methods": a["methods"], "flags": a.get("flags"), "reps": s[key]["calibration"]["reps"]}
        for k in ("candidate",) + BASES:
            ks = s[f"kernels_{k}"]
            if "kernel_sum_us" in ks:
                rec["kernel_sums"][k] = {"median_us": ks["kernel_sum_us"]["median"], "p10": ks["kernel_sum_us"]["p10"], "p90": ks["kernel_sum_us"]["p90"], "n_kernels": ks["kernels_per_call"], "names": ks["kernel_names"], "per_kernel_median_us": ks["per_kernel_median_us"], "pct_sol": 100.0 * s["sol_us"] / ks["kernel_sum_us"]["median"]}
            else:
                rec["kernel_sums"][k] = {"error": ks.get("error")}
        out["shapes"].append(rec)
    return out


def main(paths: list[str]) -> int:
    summaries = [summarize(json.loads((Path(p) / "out" / "result.json").read_text())) for p in paths]
    print(json.dumps(summaries, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

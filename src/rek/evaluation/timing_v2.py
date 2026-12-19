"""Offline analysis of REK v2 timing sessions: per-view paired verdicts under the v1 rules, device-only kernel sums, percent of speed of light, and the contamination experiment traces."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rek.evaluation.timing_stats import analyze_shape

SOL_GBPS = 1008.0
VIEWS = (
    ("launch_eager", "launch_inclusive", "eager"),
    ("launch_compiled", "launch_inclusive", "compiled"),
    ("graph_eager", "device_graph", "eager"),
    ("graph_compiled", "device_graph", "compiled"),
)


def pct_sol(sol_us: float, measured_us: float | None) -> float | None:
    if not measured_us or measured_us <= 0:
        return None
    return 100.0 * sol_us / measured_us


def _ok(d: dict | None) -> bool:
    return isinstance(d, dict) and d.get("pass") is True


def view_correct(shape_rec: dict, view: str, baseline: str) -> bool:
    after = shape_rec.get("verify_after_graphs", {})
    if view.startswith("launch"):
        rec = shape_rec[f"launch_{baseline}"]
        before, aft = rec.get("verify_before", {}), rec.get("verify_after", {})
        return bool(rec.get("input_unchanged")) and all(_ok(d.get(k)) for d in (before, aft) for k in ("candidate", "baseline"))
    return _ok(after.get("candidate")) and _ok(after.get(baseline)) and _ok(shape_rec["launch_eager"].get("verify_before", {}).get("candidate"))


def summarize_shape(shape_rec: dict, contamination: bool, kernel_proof: bool) -> dict:
    sol = float(shape_rec["sol_us"])
    out: dict = {"shape": shape_rec["shape"], "sol_us": sol, "views": {}}
    for key, kind, baseline in VIEWS:
        rec = shape_rec[key]
        ok = kernel_proof and view_correct(shape_rec, key, baseline)
        res = analyze_shape(rec["pairs"], ok, contamination, bool(rec.get("timer_limited")))
        res["reps"] = rec.get("calibration", {}).get("reps")
        res["kind"] = kind
        res["baseline"] = baseline
        for label in ("baseline", "candidate"):
            med = res["methods"][label].get("median_us")
            res["methods"][label]["pct_sol"] = pct_sol(sol, med)
        out["views"][key] = res
    kern = {}
    for label in ("eager", "compiled", "candidate"):
        k = shape_rec.get(f"kernels_{label}", {})
        if "kernel_sum_us" in k:
            med = k["kernel_sum_us"]["median"]
            kern[label] = {
                "kernels_per_call": k["kernels_per_call"],
                "kernel_sum_median_us": med,
                "p10_us": k["kernel_sum_us"]["p10"],
                "p90_us": k["kernel_sum_us"]["p90"],
                "pct_sol": pct_sol(sol, med),
                "kernel_names": k["kernel_names"],
            }
        else:
            kern[label] = {"error": k.get("error")}
    if all("kernel_sum_median_us" in kern[k] for k in kern):
        kern["ratio_eager_over_candidate"] = kern["eager"]["kernel_sum_median_us"] / kern["candidate"]["kernel_sum_median_us"]
        kern["ratio_compiled_over_candidate"] = kern["compiled"]["kernel_sum_median_us"] / kern["candidate"]["kernel_sum_median_us"]
    out["kernel_sums"] = kern
    out["compile_first_call_s"] = shape_rec.get("compile_first_call_s")
    out["compile_correct"] = shape_rec.get("compile_correct", {}).get("pass")
    return out


def summarize_session(result: dict) -> dict:
    contamination = bool(result.get("contamination_v1_rule"))
    proof = bool(result.get("kernel_proof"))
    return {
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "contamination_v1_rule": contamination,
        "gpu_state_before": result.get("gpu_state_before"),
        "gpu_state_after": result.get("gpu_state_after"),
        "kernel_proof": proof,
        "device": {k: result.get("device", {}).get(k) for k in ("device_name", "torch", "triton", "cuda_runtime", "triton_cache")},
        "shapes": [summarize_shape(s, contamination, proof) for s in result.get("shapes", [])],
    }


def load_trace(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    t = np.asarray([int(r["t_ns"]) for r in rows], dtype=np.float64) / 1e9
    u = np.asarray([int(r["util_gpu"]) for r in rows], dtype=np.float64)
    return t, u


def parse_utc(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def window_stats(t: np.ndarray, u: np.ndarray, lo: float, hi: float) -> dict:
    m = (t >= lo) & (t < hi)
    if not m.any():
        return {"n": 0}
    return {"n": int(m.sum()), "max": float(u[m].max()), "mean": float(u[m].mean()), "frac_nonzero": float((u[m] > 0).mean())}


def summarize_contam(result: dict, trace: Path) -> dict:
    t, u = load_trace(trace)
    runs = []
    for rec in result["runs"]:
        st = rec.get("gpu_state_before") or {}
        try:
            util_v1 = float(st.get("utilization.gpu"))
        except (TypeError, ValueError):
            util_v1 = None
        read_t = parse_utc(st["t_utc_remote"]) if st.get("t_utc_remote") else None
        entry = {
            "index": rec["index"], "kind": rec["kind"], "gap_s": rec["gap_s"],
            "v1_style_smi_util": util_v1, "v1_rule_flag": rec.get("contamination_v1_rule"),
        }
        spawn = rec["bench_spawn_t"]
        if read_t is not None:
            entry["smi_read_after_spawn_s"] = read_t - spawn
            entry["trace_spawn_to_read"] = window_stats(t, u, spawn, read_t)
            entry["trace_read_minus_0p5s_to_read"] = window_stats(t, u, read_t - 0.5, read_t)
        if rec.get("validate"):
            v = rec["validate"]
            entry["validate_duration_s"] = v["t_end"] - v["t_start"]
            entry["trace_after_validate_end_to_spawn"] = window_stats(t, u, v["t_end"], spawn)
            entry["trace_validate_run"] = window_stats(t, u, v["t_start"], v["t_end"])
            entry["trace_last_1s_of_validate"] = window_stats(t, u, v["t_end"] - 1.0, v["t_end"])
        else:
            entry["trace_pre_spawn_5s"] = window_stats(t, u, spawn - 5.0, spawn)
        runs.append(entry)
    return {"trace_samples": int(t.size), "trace_hz": float((t.size - 1) / (t[-1] - t[0])), "baseline_head": window_stats(t, u, t[0], t[0] + 25.0), "runs": runs}


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    result = json.loads((root / "out" / "result.json").read_text())
    if result.get("mode") == "contam":
        out = summarize_contam(result, root / "out" / "contam_trace.csv")
    else:
        out = summarize_session(result)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))


def fmt_ci(v: dict) -> str:
    lo, hi = v["ci95"]
    return f"{v['median_ratio']:.3f} [{lo:.3f}, {hi:.3f}]"


def fmt_method(m: dict) -> str:
    return f"{m['median_us']:.2f} ({m['p10_us']:.2f}/{m['p90_us']:.2f})"


def sol_cell(m: dict) -> str:
    p = m.get("pct_sol")
    return "n/a" if p is None else f"{p:.1f} %"


def build_perf_rows(roots: list[Path]) -> list[str]:
    rows = []
    for root in roots:
        result = json.loads((root / "out" / "result.json").read_text())
        ident = json.loads((root / "identity.json").read_text())
        summ = summarize_session(result)
        gs = summ["gpu_state_before"] or {}
        ga = summ["gpu_state_after"] or {}
        state = (
            f"WSL2; before: {gs.get('temperature.gpu')} C, {gs.get('clocks.sm')}/{gs.get('clocks.mem')} MHz SM/mem, {gs.get('power.draw')} W, util {gs.get('utilization.gpu')} %; "
            f"after: {ga.get('temperature.gpu')} C, {ga.get('clocks.sm')} MHz, {ga.get('power.draw')} W, throttle {ga.get('clocks_throttle_reasons.active')}; v1 contamination flag {'ON' if summ['contamination_v1_rule'] else 'off'}"
        )
        stamp = ident["mac_start_utc"][:16].replace("T", " ")
        code = f"job {ident['job_sha256'][:12]}"
        order_seed = json.loads((root / "job" / "job.json").read_text())["order_seed"]
        cmd = f"`timing_v2_driver bench2 --job-id {summ['job_id']} --order-seed {order_seed} --settle-s 5`"
        for sh in summ["shapes"]:
            shape = sh["shape"]
            for key, view in sh["views"].items():
                name = f"{view['kind']} vs {view['baseline']}"
                flags = ",".join(view["flags"]) or "none"
                rows.append(
                    f"| {stamp} | {code} | v2 paired {name} | {cmd} | {state} | {shape} | {fmt_method(view['methods']['baseline'])} | {fmt_method(view['methods']['candidate'])} | {fmt_ci(view)} | {sol_cell(view['methods']['candidate'])} | correctness {'pass' if view['correctness_ok'] else 'FAIL'}; flags {flags}; reps {view['reps']} | {view['verdict']} |"
                )
            k = sh["kernel_sums"]
            rows.append(
                f"| {stamp} | {code} | v2 profiler kernel-sum per call | same | same | {shape} | eager {k['eager']['kernel_sum_median_us']:.2f} us ({k['eager']['kernels_per_call']} kernels); compiled {k['compiled']['kernel_sum_median_us']:.2f} us (1 kernel) | candidate {k['candidate']['kernel_sum_median_us']:.2f} us ({k['candidate']['kernels_per_call']} kernels) | eager/cand {k['ratio_eager_over_candidate']:.2f}; compiled/cand {k['ratio_compiled_over_candidate']:.2f} | cand {sol_cell(k['candidate'])}; compiled {sol_cell(k['compiled'])}; eager {sol_cell(k['eager'])} | compile first call {sh['compile_first_call_s']:.2f} s, correct {sh['compile_correct']} | informational |"
            )
    return rows

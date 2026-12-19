"""Device-side runner for T3d: float64 correctness, paired launch-inclusive timing, CUDA-graph timing and profiler kernel sums of the emitted fused residual RMSNorm Triton kernel against eager, torch.compile and F.rms_norm baselines."""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_runner as g
import timing_v2_runner as t


def warm_gpu(torch, seconds):
    big = torch.randn(1 << 26, device="cuda")
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(20):
            big.mul_(1.0001)
        torch.cuda.synchronize()
    del big
    torch.cuda.synchronize()


def reference(eps, x, r, w, b):
    h = x.astype(np.float64) + r.astype(np.float64)
    o = h / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + eps) * w.astype(np.float64)
    if b is not None:
        o = o + b.astype(np.float64)
    return o, h


def sol_bytes(rows, width, has_b):
    return (4 * rows * width + width * (2 if has_b else 1)) * 4


def check_pair(torch, out, ref, device, tol):
    o, h = out
    return {"out": g.check_output(torch, o, ref[0].astype(np.float32), device, tol), "residual": g.check_output(torch, h, ref[1].astype(np.float32), device, tol)}


def launch_pairs(torch, cand, base, job):
    for fn in (cand, base):
        for _ in range(int(job["warmup"])):
            fn(None)
        torch.cuda.synchronize()
    probe = 50
    per = [g.time_block(torch, fn, None, probe) / probe for fn in (base, cand)]
    needed = math.ceil(float(job["target_block_ms"]) / max(min(per), 1e-6))
    reps = max(1, min(int(job["rep_cap"]), needed))
    orders = ["AB"] * (int(job["pairs"]) // 2) + ["BA"] * (int(job["pairs"]) // 2)
    random.Random(int(job["order_seed"])).shuffle(orders)
    fns = {"A": ("baseline", base), "B": ("candidate", cand)}
    pairs = []
    for i, order in enumerate(orders):
        entry = {"pair": i, "order": order, "reps": reps}
        for slot in order:
            label, fn = fns[slot]
            entry[f"{label}_ms"] = g.time_block(torch, fn, None, reps)
        pairs.append(entry)
    return {"calibration": {"per_call_ms": {"baseline": per[0], "candidate": per[1]}, "reps": reps, "needed": needed, "cap": int(job["rep_cap"])}, "timer_limited": needed > int(job["rep_cap"]), "pairs": pairs}


def mode_fused(torch, triton, job_dir, job):
    out_dir = os.path.join(job_dir, "out")
    sampler = t.start_sampler(os.path.join(out_dir, "t3d_trace.csv"))
    res = {"mode": "fused", "variant": job["variant"], "device": g.device_info(torch, triton)}
    res["gpu_state_before_literal_v1_position"] = g.gpu_state()
    time.sleep(float(job["settle_s"]))
    res["gpu_state_before"] = g.gpu_state()
    res["smi_q_before"] = t.smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    try:
        util = float(res["gpu_state_before"].get("utilization.gpu", "nan"))
    except ValueError:
        util = float("nan")
    res["contamination_v1_rule"] = not (util <= float(job["contamination_util_pct"]))
    mod = g.load_module(os.path.join(job_dir, "bundles", job["bundle"]), 0)
    res["kernel_name"] = mod.KERNEL_NAME
    res["module_limits"] = {"MAX_WIDTH": mod.MAX_WIDTH, "MAX_ROWS": mod.MAX_ROWS}
    has_b = bool(job["has_b"])
    eps = float(job["eps"])
    import torch.nn.functional as F

    def eager(x, r, w, b):
        h = x + r
        o = h * torch.rsqrt(torch.pow(h, 2).mean(dim=-1, keepdim=True) + eps) * w
        return (o + b if b is not None else o), h

    def frms(x, r, w, b):
        h = x + r
        o = F.rms_norm(h, (h.shape[-1],), w, eps)
        return (o + b if b is not None else o), h

    shapes = []
    limits = (mod.MAX_ROWS, mod.MAX_WIDTH)
    for rows, width in job["shapes"]:
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x_np = rng.standard_normal((rows, width)).astype(np.float32)
        r_np = rng.standard_normal((rows, width)).astype(np.float32)
        w_np = (1.0 + 0.5 * rng.standard_normal(width)).astype(np.float32)
        b_np = (0.1 * rng.standard_normal(width)).astype(np.float32) if has_b else None
        ref = reference(eps, x_np, r_np, w_np, b_np)
        x, r, w = (torch.from_numpy(a).to("cuda") for a in (x_np, r_np, w_np))
        b = torch.from_numpy(b_np).to("cuda") if has_b else None
        rec = {"shape": [rows, width], "sol_us": sol_bytes(rows, width, has_b) / (t.SOL_GBPS * 1e9) * 1e6, "sol_bytes": sol_bytes(rows, width, has_b), "working_set_bytes": sol_bytes(rows, width, has_b)}
        rec["in_envelope"] = rows <= limits[0] and width <= limits[1]
        rec["geometry"] = {"grid": [rows], "programs_per_row": 1, "block": int(triton.next_power_of_2(width)), "num_warps": int(mod._num_warps(triton.next_power_of_2(width)))}
        if not rec["in_envelope"]:
            try:
                kw = {"x": x, "r": r, "w": w}
                if has_b:
                    kw["b"] = b
                mod.run(**kw)
                rec["unpatched_run"] = "ran"
            except Exception as exc:
                rec["unpatched_run"] = type(exc).__name__ + ": " + str(exc)
            mod.MAX_ROWS, mod.MAX_WIDTH = max(rows, 64), max(width, 4096)

        def ours(_, x=x, r=r, w=w, b=b):
            kw = {"x": x, "r": r, "w": w}
            if b is not None:
                kw["b"] = b
            d = mod.run(**kw)
            return d["out"], d["residual"]

        torch._dynamo.reset()
        comp_fn = torch.compile(eager, dynamic=False)
        t1 = time.perf_counter()
        comp_fn(x, r, w, b)
        torch.cuda.synchronize()
        rec["compile_first_call_s"] = time.perf_counter() - t1
        fns = {
            "candidate": ours,
            "eager": lambda _, x=x, r=r, w=w, b=b: eager(x, r, w, b),
            "compiled": lambda _, x=x, r=r, w=w, b=b: comp_fn(x, r, w, b),
            "frms": lambda _, x=x, r=r, w=w, b=b: frms(x, r, w, b),
        }
        rec["correct_before"] = {k: check_pair(torch, f(None), ref, x.device, job["tolerance"]) for k, f in fns.items()}
        rec["input_bits_before"] = [float(x.double().sum()), float(r.double().sum())]
        warm_gpu(torch, float(job["warm_s"]))
        rec["gpu_state_after_warm"] = g.gpu_state()
        for k in ("eager", "compiled", "frms"):
            rec[f"launch_{k}"] = launch_pairs(torch, fns["candidate"], fns[k], job)
        for k, f in fns.items():
            rec[f"kernels_{k}"] = t.kernel_durations(torch, f, None, int(job["calls"]))
        for k in ("eager", "compiled", "frms"):
            rec[f"graph_{k}"] = t.graph_pairs(torch, fns["candidate"], fns[k], None, job)
        rec["correct_after"] = {k: check_pair(torch, f(None), ref, x.device, job["tolerance"]) for k, f in fns.items()}
        rec["inputs_unchanged"] = rec["input_bits_before"] == [float(x.double().sum()), float(r.double().sum())]
        shapes.append(rec)
    names = g.profile_kernels(torch, lambda _x: fns["candidate"](None), None)
    res["profiler_cuda_kernels"] = names
    res["kernel_proof"] = res["kernel_name"] in names
    res["shapes"] = shapes
    time.sleep(1.0)
    res["gpu_state_after"] = g.gpu_state()
    res["smi_q_after"] = t.smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    t.stop_sampler(sampler)
    return res


def main(argv):
    if len(argv) >= 3 and argv[1] == "sampler":
        return t.run_sampler(argv[2])
    mode, job_dir = argv[1], argv[2]
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    result = {"runner_pid": os.getpid(), "t_start_utc_remote": g.utc_now()}
    code = g.EXIT_OK
    try:
        with open(os.path.join(job_dir, "job.json"), "r", encoding="utf-8") as fh:
            job = json.load(fh)
        result["job_id"] = job.get("job_id")
        import torch
        import triton

        torch.cuda.set_device(0)
        result.update(mode_fused(torch, triton, job_dir, job))
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "runner_error"
        result["error"] = g.short_error(exc)
        result["traceback_tail"] = traceback.format_exc().splitlines()[-8:]
        code = g.EXIT_CONTRACT
    result["t_end_utc_remote"] = g.utc_now()
    with open(os.path.join(job_dir, "out", "result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, sort_keys=True, default=str)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

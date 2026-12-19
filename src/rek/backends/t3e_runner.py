"""Device-side runner for T3e: proves full output coverage of the emitted fused residual RMSNorm kernel, then times it with and without the NaN prefill against torch.compile, F.rms_norm and eager, warm (same buffers) and cold (rotating buffers larger than L2)."""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_runner as g
import t3d_runner as d
import timing_v2_runner as t

PREFILL_LINE = 'outs = {name: torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device) for name in OUTPUTS}'
EMPTY_LINE = "outs = {name: torch.empty((rows, width), dtype=torch.float32, device=x.device) for name in OUTPUTS}"
SENTINELS = (float("nan"), 1e30, -1e30, 3.0e38)
COVERAGE_EXTRA = [[3, 1000], [5, 3000], [1, 1], [64, 129], [7, 4095]]
L2_BYTES = 72 * 1024 * 1024
COLD_FOOTPRINT = 3 * L2_BYTES
COLD_CAP = 3072
WARM_REPS = 200


def make_noprefill_source(src):
    assert src.count(PREFILL_LINE) == 1
    return src.replace(PREFILL_LINE, EMPTY_LINE)


def launch_into(torch, triton, mod, kw, outs):
    rows, width = kw["x"].shape
    block = triton.next_power_of_2(width)
    args = [kw[n] for n in mod.INPUTS] + [outs[n] for n in mod.OUTPUTS]
    getattr(mod, mod.KERNEL_NAME)[(rows,)](*args, width, kw["x"].stride(0), BLOCK=block, num_warps=mod._num_warps(block))
    torch.cuda.synchronize()


def coverage(torch, triton, mod_nan, mod_empty, kw, ref, device, tol):
    rows, width = kw["x"].shape
    runs = {}
    for s in SENTINELS:
        outs = {n: torch.full((rows, width), s, dtype=torch.float32, device=device) for n in mod_nan.OUTPUTS}
        launch_into(torch, triton, mod_nan, kw, outs)
        runs[s] = outs
    base = runs[SENTINELS[0]]
    identical = all(g.bits_equal(torch, runs[s][n], base[n]) for s in SENTINELS[1:] for n in base)
    finite = all(bool(torch.isfinite(base[n]).all()) for n in base)
    no_sentinel_left = all(not bool((base[n] == s).any()) for n in base for s in SENTINELS[1:])
    run_nan = mod_nan.run(**kw)
    torch.cuda.synchronize()
    empty_bits = True
    for s in SENTINELS:
        junk = [torch.full((rows, width), s, dtype=torch.float32, device=device) for _ in range(2)]
        del junk
        run_empty = mod_empty.run(**kw)
        torch.cuda.synchronize()
        empty_bits = empty_bits and all(g.bits_equal(torch, run_empty[n], run_nan[n]) for n in run_nan)
    correct = d.check_pair(torch, (run_empty["out"], run_empty["residual"]), ref, device, tol)
    return {
        "shape": [rows, width],
        "prefills": [repr(s) for s in SENTINELS],
        "identical_across_prefills": identical,
        "all_finite": finite,
        "no_sentinel_left": no_sentinel_left,
        "empty_variant_bitwise_equal_to_nan_variant": empty_bits,
        "empty_variant_correct": correct,
        "pass": bool(identical and finite and no_sentinel_left and empty_bits and correct["out"]["pass"] and correct["residual"]["pass"]),
    }


def graph_of(torch, fn, calls, keep_outputs):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn(0)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    keep = []
    with torch.cuda.graph(graph):
        for i in range(calls):
            result = fn(i)
            if keep_outputs:
                keep.append(result)
    torch.cuda.synchronize()
    return graph, keep


def stats(vals):
    a = np.asarray(vals)
    return {"median_us": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)), "n": len(vals)}


def time_shape(torch, rows, width, has_b, eps, methods_for, rounds, seed):
    rng = np.random.default_rng([seed, rows, width])
    bytes_call = 4 * rows * width * 4
    k_cold = int(min(COLD_CAP, max(2, math.ceil(COLD_FOOTPRINT / bytes_call))))
    xs = [torch.from_numpy(rng.standard_normal((rows, width)).astype(np.float32)).to("cuda") for _ in range(k_cold)]
    rs = [torch.from_numpy(rng.standard_normal((rows, width)).astype(np.float32)).to("cuda") for _ in range(k_cold)]
    w = torch.from_numpy((1.0 + 0.5 * rng.standard_normal(width)).astype(np.float32)).to("cuda")
    b = torch.from_numpy((0.1 * rng.standard_normal(width)).astype(np.float32)).to("cuda") if has_b else None
    methods = methods_for(xs[0], rs[0], w, b)
    graphs = {}
    for name, fn in methods.items():
        cold, keep_c = graph_of(torch, lambda i, fn=fn: fn(xs[i], rs[i], w, b), k_cold, True)
        warm, keep_w = graph_of(torch, lambda i, fn=fn: fn(xs[0], rs[0], w, b), WARM_REPS, False)
        graphs[name] = {"cold": (cold, keep_c, k_cold), "warm": (warm, None, WARM_REPS)}
    samples = {(n, kind): [] for n in graphs for kind in ("cold", "warm")}
    order_rng = random.Random(seed)
    names = list(graphs)
    for kind in ("cold", "warm"):
        for n in names:
            t.replay_block(torch, graphs[n][kind][0])
    for _ in range(rounds):
        order_rng.shuffle(names)
        for n in names:
            for kind in ("cold", "warm"):
                gr, _, calls = graphs[n][kind]
                samples[(n, kind)].append(t.replay_block(torch, gr) * 1000.0 / calls)
    out = {
        "k_cold": k_cold,
        "cold_footprint_mb": k_cold * bytes_call / 1e6,
        "warm_footprint_mb": bytes_call / 1e6,
        "l2_mb": L2_BYTES / 1e6,
        "methods": {n: {kind: stats(samples[(n, kind)]) for kind in ("cold", "warm")} for n in graphs},
    }
    for gr in graphs.values():
        for kind in ("cold", "warm"):
            del gr[kind]
    del graphs, xs, rs
    torch.cuda.empty_cache()
    return out


def mode_t3e(torch, triton, job_dir, job):
    out_dir = os.path.join(job_dir, "out")
    res = {"mode": "t3e", "variant": job["variant"], "device": g.device_info(torch, triton)}
    time.sleep(float(job["settle_s"]))
    res["gpu_state_before"] = g.gpu_state()
    res["smi_q_before"] = t.smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    src = open(os.path.join(job_dir, "bundles", job["bundle"]), "r", encoding="utf-8").read()
    nopre = make_noprefill_source(src)
    nopre_path = os.path.join(out_dir, "fused_noprefill.py")
    with open(nopre_path, "w", encoding="utf-8") as fh:
        fh.write(nopre)
    res["noprefill_diff_lines"] = [[a, b] for a, b in zip(src.splitlines(), nopre.splitlines()) if a != b]
    mod_nan = g.load_module(os.path.join(job_dir, "bundles", job["bundle"]), 0)
    mod_empty = g.load_module(nopre_path, 1)
    for m in (mod_nan, mod_empty):
        m.MAX_ROWS, m.MAX_WIDTH = 4096, 8192
    res["limits_raised_for_both"] = [4096, 8192]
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

    def kw_of(x, r, w, b):
        k = {"x": x, "r": r, "w": w}
        if b is not None:
            k["b"] = b
        return k

    cov = []
    for rows, width in [list(s) for s in job["shapes"]] + COVERAGE_EXTRA:
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x_np = rng.standard_normal((rows, width)).astype(np.float32)
        r_np = rng.standard_normal((rows, width)).astype(np.float32)
        w_np = (1.0 + 0.5 * rng.standard_normal(width)).astype(np.float32)
        b_np = (0.1 * rng.standard_normal(width)).astype(np.float32) if has_b else None
        ref = d.reference(eps, x_np, r_np, w_np, b_np)
        x, r, w = (torch.from_numpy(a).to("cuda") for a in (x_np, r_np, w_np))
        b = torch.from_numpy(b_np).to("cuda") if has_b else None
        cov.append(coverage(torch, triton, mod_nan, mod_empty, kw_of(x, r, w, b), ref, x.device, job["tolerance"]))
    res["coverage"] = cov
    res["coverage_all_pass"] = all(c["pass"] for c in cov)
    if not res["coverage_all_pass"]:
        res["timing_skipped"] = "coverage failed"
        return res

    shapes = []
    for rows, width in job["shapes"]:
        def methods_for(x, r, w, b, rows=rows, width=width):
            torch._dynamo.reset()
            comp = torch.compile(eager, dynamic=False)
            comp(x, r, w, b)
            torch.cuda.synchronize()

            def ours(mod):
                def f(x, r, w, b):
                    o = mod.run(**kw_of(x, r, w, b))
                    return o["out"], o["residual"]
                return f

            return {"cand_nan": ours(mod_nan), "cand_empty": ours(mod_empty), "compiled": comp, "frms": frms, "eager": eager}

        d.warm_gpu(torch, float(job["warm_s"]))
        rec = {"shape": [rows, width], "sol_bytes": d.sol_bytes(rows, width, has_b)}
        rec["sol_us"] = rec["sol_bytes"] / (t.SOL_GBPS * 1e9) * 1e6
        rec["gpu_state_before_shape"] = g.gpu_state()
        rec.update(time_shape(torch, rows, width, has_b, eps, methods_for, int(job["rounds"]), int(job["order_seed"])))
        for n, kinds in rec["methods"].items():
            for kind, s in kinds.items():
                s["pct_sol"] = rec["sol_us"] / s["median_us"] * 100.0
        shapes.append(rec)
    res["shapes"] = shapes
    time.sleep(1.0)
    res["gpu_state_after"] = g.gpu_state()
    res["smi_q_after"] = t.smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    return res


def main(argv):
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
        result.update(mode_t3e(torch, triton, job_dir, job))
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

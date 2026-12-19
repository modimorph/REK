"""Standalone REK v2 timing runner for the device-side Python: NVML sampler, contamination experiment, and paired timing with launch-inclusive, CUDA-graph, profiler and torch.compile views."""
from __future__ import annotations

import ctypes
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_runner as g

SAMPLE_HZ = 20.0
SOL_GBPS = 1008.0
GRAPH_REP_CAP = 4000


class Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class MemInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def run_sampler(out_path: str, hz: float = SAMPLE_HZ) -> int:
    import signal

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    lib.nvmlInit_v2()
    handle = ctypes.c_void_p()
    lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
    util, mem = Util(), MemInfo()
    period = 1.0 / hz
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("t_ns,util_gpu,util_mem,mem_used_mib\n")
        nxt = time.perf_counter()
        n = 0
        while not stop["flag"]:
            t_ns = time.time_ns()
            lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util))
            lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
            fh.write(f"{t_ns},{util.gpu},{util.memory},{mem.used // (1024 * 1024)}\n")
            n += 1
            if n % 20 == 0:
                fh.flush()
            nxt += period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.perf_counter()
    return 0


def start_sampler(path: str) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "sampler", path])
    time.sleep(0.5)
    return proc


def stop_sampler(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def smi_with_clock() -> dict:
    t0 = time.time()
    state = g.gpu_state()
    return {"state": state, "t_call_start": t0, "t_call_end": time.time()}


def run_child(argv: list[str], log_path: str) -> dict:
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT).returncode
    return {"t_start": t0, "t_end": time.time(), "rc": rc}


def mode_sample(job_dir: str, job: dict) -> dict:
    out_dir = os.path.join(job_dir, "out")
    path = os.path.join(out_dir, "guard_trace.csv")
    proc = start_sampler(path)
    t0 = time.time()
    smi_rows = []
    while time.time() - t0 < float(job["seconds"]):
        smi_rows.append({"t": time.time(), **g.gpu_state()})
        time.sleep(5.0)
    stop_sampler(proc)
    return {"mode": "sample", "t_start": t0, "t_end": time.time(), "smi_rows": smi_rows}


def mode_contam(job_dir: str, job: dict) -> dict:
    out_dir = os.path.join(job_dir, "out")
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_runner.py")
    sampler = start_sampler(os.path.join(out_dir, "contam_trace.csv"))
    conds = []
    for rep in range(int(job["reps"])):
        conds += [("idle_to_bench", None), ("val_gap", 0.0), ("val_gap", 3.0), ("val_gap", 15.0)]
    random.Random(int(job["order_seed"])).shuffle(conds)
    runs = []
    time.sleep(float(job["baseline_s"]))
    for i, (kind, gap) in enumerate(conds):
        rec = {"index": i, "kind": kind, "gap_s": gap}
        time.sleep(float(job["settle_s"]))
        if kind == "val_gap":
            vdir = os.path.join(job_dir, "val")
            rec["validate"] = run_child([sys.executable, "-I", runner, "validate", vdir], os.path.join(out_dir, f"val_{i}.log"))
            time.sleep(gap)
        bdir = os.path.join(job_dir, "bench")
        rec["bench_spawn_t"] = time.time()
        rec["bench"] = run_child([sys.executable, "-I", runner, "bench", bdir], os.path.join(out_dir, f"bench_{i}.log"))
        res_path = os.path.join(bdir, "out", "result.json")
        with open(res_path, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        rec["gpu_state_before"] = res.get("gpu_state_before")
        rec["contamination_v1_rule"] = res.get("contamination")
        rec["runner_t_start_utc"] = res.get("t_start_utc_remote")
        rec["runner_t_end_utc"] = res.get("t_end_utc_remote")
        runs.append(rec)
    time.sleep(float(job["baseline_s"]))
    stop_sampler(sampler)
    return {"mode": "contam", "runs": runs}


PROBE_CODE = (
    "import time,sys\n"
    "m=[('start',time.time())]\n"
    "import torch\n"
    "m.append(('import_torch',time.time()))\n"
    "import triton\n"
    "m.append(('import_triton',time.time()))\n"
    "torch.cuda.set_device(0)\n"
    "m.append(('set_device',time.time()))\n"
    "torch.cuda.get_device_properties(0)\n"
    "m.append(('device_properties',time.time()))\n"
    "torch.cuda.mem_get_info()\n"
    "m.append(('mem_get_info',time.time()))\n"
    "torch.zeros(1,device='cuda').add_(1);torch.cuda.synchronize()\n"
    "m.append(('first_kernel',time.time()))\n"
    "time.sleep(1.5)\n"
    "m.append(('end',time.time()))\n"
    "print(m)\n"
)


def mode_ctxprobe(job_dir: str, job: dict) -> dict:
    out_dir = os.path.join(job_dir, "out")
    sampler = start_sampler(os.path.join(out_dir, "ctxprobe_trace.csv"))
    time.sleep(float(job["baseline_s"]))
    runs = []
    for i in range(int(job["reps"])):
        time.sleep(float(job["settle_s"]))
        proc = subprocess.run([sys.executable, "-I", "-c", PROBE_CODE], capture_output=True, text=True)
        runs.append({"index": i, "rc": proc.returncode, "marks": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else None, "err": proc.stderr[-200:]})
    time.sleep(float(job["baseline_s"]))
    stop_sampler(sampler)
    return {"mode": "ctxprobe", "runs": runs}


def sol_us(rows: int, width: int) -> float:
    return 2.0 * rows * width * 4 / (SOL_GBPS * 1e9) * 1e6


def make_graph(torch, fn, x, reps: int):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn(x)
    torch.cuda.synchronize()
    return graph


def replay_block(torch, graph) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def graph_pairs(torch, cand, base, x, job: dict) -> dict:
    t0 = time.perf_counter()
    probe_reps = 200
    gc, gb = make_graph(torch, cand, x, probe_reps), make_graph(torch, base, x, probe_reps)
    per_call = {}
    for label, gr in (("baseline", gb), ("candidate", gc)):
        replay_block(torch, gr)
        per_call[label] = statistics.median(replay_block(torch, gr) for _ in range(5)) / probe_reps
    faster = max(min(per_call.values()), 1e-6)
    needed = math.ceil(float(job["target_block_ms"]) / faster)
    reps = max(1, min(GRAPH_REP_CAP, needed))
    del gc, gb
    gc, gb = make_graph(torch, cand, x, reps), make_graph(torch, base, x, reps)
    for gr in (gc, gb):
        for _ in range(int(job["warmup"])):
            gr.replay()
    torch.cuda.synchronize()
    orders = ["AB"] * (int(job["pairs"]) // 2) + ["BA"] * (int(job["pairs"]) // 2)
    random.Random(int(job["order_seed"])).shuffle(orders)
    fns = {"A": ("baseline", gb), "B": ("candidate", gc)}
    pairs = []
    for i, order in enumerate(orders):
        entry = {"pair": i, "order": order, "reps": reps, "t_utc_remote": g.utc_now()}
        for slot in order:
            label, gr = fns[slot]
            entry[f"{label}_ms"] = replay_block(torch, gr)
        pairs.append(entry)
    return {
        "calibration": {"probe_reps": probe_reps, "per_call_ms": per_call, "reps": reps, "needed": needed, "cap": GRAPH_REP_CAP},
        "timer_limited": needed > GRAPH_REP_CAP,
        "capture_and_calibration_s": time.perf_counter() - t0,
        "pairs": pairs,
    }


def kernel_durations(torch, fn, x, calls: int = 60) -> dict:
    from torch.profiler import ProfilerActivity, profile

    for _ in range(5):
        fn(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as dry:
        fn(x)
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn(x)
        torch.cuda.synchronize()
    ev = sorted((e for e in prof.events() if getattr(e.device_type, "name", "") == "CUDA"), key=lambda e: e.time_range.start)
    per = len(ev) // calls if calls else 0
    if per == 0 or len(ev) % calls:
        return {"error": f"{len(ev)} kernel events for {calls} calls", "names": sorted({e.name[:80] for e in ev})}
    sums = [sum(e.device_time for e in ev[i * per:(i + 1) * per]) for i in range(calls)]
    spans = [(ev[(i + 1) * per - 1].time_range.end - ev[i * per].time_range.start) for i in range(calls)]
    arr, sp = np.asarray(sums), np.asarray(spans)
    return {
        "calls": calls,
        "kernels_per_call": per,
        "kernel_names": [e.name[:80] for e in ev[:per]],
        "per_kernel_median_us": [float(np.median([ev[i * per + j].device_time for i in range(calls)])) for j in range(per)],
        "kernel_sum_us": {"median": float(np.median(arr)), "p10": float(np.percentile(arr, 10)), "p90": float(np.percentile(arr, 90))},
        "first_to_last_kernel_span_us": {"median": float(np.median(sp)), "p10": float(np.percentile(sp, 10)), "p90": float(np.percentile(sp, 90))},
        "all_kernel_sums_us": [float(v) for v in arr],
    }


def mode_bench2(torch, triton, job_dir: str, job: dict) -> dict:
    ir = job["ir"]
    family = ir["family"]
    eps = ir["parameters"].get("epsilon")
    out_dir = os.path.join(job_dir, "out")
    sampler = start_sampler(os.path.join(out_dir, "bench2_trace.csv"))
    result: dict = {"mode": "bench2", "sampler_start_t": time.time()}
    result["context_init_start_t"] = time.time()
    result["device"] = g.device_info(torch, triton)
    result["context_init_end_t"] = time.time()
    result["family"] = family
    literal = smi_with_clock()
    result["gpu_state_before_literal_v1_position"] = literal["state"]
    result["gpu_state_before_literal_clock"] = {"t_start": literal["t_call_start"], "t_end": literal["t_call_end"]}
    time.sleep(float(job.get("settle_s", 0.0)))
    before = smi_with_clock()
    result["gpu_state_before"] = before["state"]
    result["gpu_state_before_clock"] = {"t_start": before["t_call_start"], "t_end": before["t_call_end"]}
    try:
        util = float(before["state"].get("utilization.gpu", "nan"))
    except ValueError:
        util = float("nan")
    result["contamination_v1_rule"] = not (util <= float(job["contamination_util_pct"]))
    path = os.path.join(job_dir, "bundles", job["bundles"]["candidate"])
    t0 = time.perf_counter()
    mod = g.load_module(path, 0)
    result["candidate_import_s"] = time.perf_counter() - t0
    result["candidate_kernel_name"] = getattr(mod, "KERNEL_NAME", None)
    base_name, base = g.eager_baseline(torch, family, eps)
    result["baseline_names"] = {"eager": base_name, "compiled": "torch_compile_" + base_name.replace("torch_eager_", "")}
    result["torch_compile_cache"] = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    shapes = []
    for shape in job["shapes"]:
        rows, width = shape
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x_np = rng.standard_normal((rows, width)).astype(np.float32)
        x = torch.from_numpy(x_np).to("cuda")
        expected = g.reference64(family, eps, x_np)
        rec: dict = {"shape": [rows, width], "sol_us": sol_us(rows, width), "logical_bytes_per_call": 2 * rows * width * 4}
        t_start = time.time()
        rec["launch_eager"] = g.bench_shape(torch, mod.run, base, family, eps, shape, job)
        t1 = time.perf_counter()
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        y = comp(x)
        torch.cuda.synchronize()
        rec["compile_first_call_s"] = time.perf_counter() - t1
        rec["compile_correct"] = g.check_output(torch, y, expected, x.device, job["tolerance"])
        rec["launch_compiled"] = g.bench_shape(torch, mod.run, comp, family, eps, shape, job)
        for label, fn in (("eager", base), ("compiled", comp), ("candidate", mod.run)):
            rec[f"kernels_{label}"] = kernel_durations(torch, fn, x)
        rec["graph_eager"] = graph_pairs(torch, mod.run, base, x, job)
        rec["graph_compiled"] = graph_pairs(torch, mod.run, comp, x, job)
        gy_c = mod.run(x)
        gy_b = base(x)
        gy_k = comp(x)
        torch.cuda.synchronize()
        rec["verify_after_graphs"] = {k: g.check_output(torch, v, expected, x.device, job["tolerance"]) for k, v in (("candidate", gy_c), ("eager", gy_b), ("compiled", gy_k))}
        rec["t_start"], rec["t_end"] = t_start, time.time()
        shapes.append(rec)
    probe = torch.from_numpy(np.random.default_rng(0).standard_normal((4, 1024)).astype(np.float32)).to("cuda")
    names = g.profile_kernels(torch, mod.run, probe)
    result["profiler_cuda_kernels"] = names
    result["kernel_proof"] = result["candidate_kernel_name"] in names
    result["shapes"] = shapes
    time.sleep(1.0)
    result["gpu_state_after"] = g.gpu_state()
    stop_sampler(sampler)
    return result


def per_kernel_stats(torch, fn, x, calls: int) -> dict:
    from torch.profiler import ProfilerActivity, profile

    for _ in range(10):
        fn(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as dry:
        fn(x)
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn(x)
        torch.cuda.synchronize()
    ev = sorted((e for e in prof.events() if getattr(e.device_type, "name", "") == "CUDA"), key=lambda e: e.time_range.start)
    per = len(ev) // calls
    if per == 0 or len(ev) % calls:
        return {"error": f"{len(ev)} kernel events for {calls} calls"}
    kernels = []
    for j in range(per):
        vals = np.asarray([ev[i * per + j].device_time for i in range(calls)])
        kernels.append({
            "name": ev[j].name[:80],
            "median_us": float(np.median(vals)),
            "p10_us": float(np.percentile(vals, 10)),
            "p90_us": float(np.percentile(vals, 90)),
            "min_us": float(vals.min()),
            "max_us": float(vals.max()),
        })
    total = np.asarray([sum(ev[i * per + j].device_time for j in range(per)) for i in range(calls)])
    return {
        "calls": calls,
        "kernels": kernels,
        "sum_median_us": float(np.median(total)),
        "sum_p10_us": float(np.percentile(total, 10)),
        "sum_p90_us": float(np.percentile(total, 90)),
    }


def smi_query(flags: str) -> str:
    return subprocess.run(["nvidia-smi", "-q", "-d", flags], capture_output=True, text=True, timeout=30).stdout


def mode_kernels(torch, triton, job_dir: str, job: dict) -> dict:
    ir = job["ir"]
    family = ir["family"]
    eps = ir["parameters"].get("epsilon")
    out_dir = os.path.join(job_dir, "out")
    sampler = start_sampler(os.path.join(out_dir, "kernels_trace.csv"))
    result: dict = {"mode": "kernels", "device": g.device_info(torch, triton)}
    time.sleep(float(job.get("settle_s", 0.0)))
    result["gpu_state_before"] = g.gpu_state()
    result["smi_q_before"] = smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    mod = g.load_module(os.path.join(job_dir, "bundles", job["bundles"]["candidate"]), 0)
    base_name, base = g.eager_baseline(torch, family, eps)
    shapes = []
    for shape in job["shapes"]:
        rows, width = shape
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x_np = rng.standard_normal((rows, width)).astype(np.float32)
        x = torch.from_numpy(x_np).to("cuda")
        expected = g.reference64(family, eps, x_np)
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        comp(x)
        torch.cuda.synchronize()
        rec = {
            "shape": [rows, width],
            "compile_correct": g.check_output(torch, comp(x), expected, x.device, job["tolerance"]),
            "candidate_correct": g.check_output(torch, mod.run(x), expected, x.device, job["tolerance"]),
            "candidate": per_kernel_stats(torch, mod.run, x, int(job["calls"])),
            "compiled": per_kernel_stats(torch, comp, x, int(job["calls"])),
        }
        shapes.append(rec)
    result["shapes"] = shapes
    time.sleep(1.0)
    result["gpu_state_after"] = g.gpu_state()
    result["smi_q_after"] = smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")
    stop_sampler(sampler)
    return result


def mode_loadprobe(torch, triton, job_dir: str, job: dict) -> dict:
    fields = "clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active"
    x = torch.randn(64, 4096, device="cuda")
    big = torch.randn(1 << 26, device="cuda")
    samples = []
    t_end = time.time() + float(job["seconds"])
    while time.time() < t_end:
        for _ in range(200):
            big.mul_(1.0001).add_(0.5).tanh_()
        for _ in range(200):
            x.mul_(1.0001)
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip()
        samples.append({"t": time.time(), "row": out})
    torch.cuda.synchronize()
    return {"mode": "loadprobe", "fields": fields, "samples": samples, "smi_q_end": smi_query("PERFORMANCE,CLOCK,POWER,TEMPERATURE")}


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "sampler":
        return run_sampler(argv[2])
    if len(argv) != 3 or argv[1] not in ("sample", "contam", "bench2", "ctxprobe", "kernels", "loadprobe"):
        print("usage: timing_v2_runner.py sample|contam|bench2|ctxprobe|kernels|loadprobe JOB_DIR", file=sys.stderr)
        return g.EXIT_CONTRACT
    mode, job_dir = argv[1], argv[2]
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    result: dict = {"runner_pid": os.getpid(), "t_start_utc_remote": g.utc_now()}
    code = g.EXIT_OK
    try:
        with open(os.path.join(job_dir, "job.json"), "r", encoding="utf-8") as fh:
            job = json.load(fh)
        result["job_id"] = job.get("job_id")
        if mode in ("bench2", "kernels", "loadprobe"):
            import torch
            import triton

            torch.cuda.set_device(0)
            result.update({"bench2": mode_bench2, "kernels": mode_kernels, "loadprobe": mode_loadprobe}[mode](torch, triton, job_dir, job))
        elif mode == "contam":
            result.update(mode_contam(job_dir, job))
        elif mode == "ctxprobe":
            result.update(mode_ctxprobe(job_dir, job))
        else:
            result.update(mode_sample(job_dir, job))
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

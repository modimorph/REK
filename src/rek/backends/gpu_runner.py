"""Standalone REK GPU job runner for the device-side Python (torch + triton): validates emitted kernel bundles and runs the paired timing protocol, writing raw evidence into the job directory."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

EXIT_OK = 0
EXIT_CONTRACT = 2
EXIT_BACKEND_UNAVAILABLE = 3

SMI_FIELDS = (
    "name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,"
    "memory.used,memory.total,clocks_throttle_reasons.active,driver_version"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def gpu_state() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        values = [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]
        keys = SMI_FIELDS.split(",")
        state = dict(zip(keys, values))
        state["units"] = "C, MHz, MHz, W, %, MiB, MiB"
        state["t_utc_remote"] = utc_now()
        return state
    except Exception as exc:
        return {"error": type(exc).__name__}


def device_info(torch, triton) -> dict:
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": int(props.total_memory),
        "free_memory_bytes": int(free),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "triton_cache": "fresh_per_job" if os.environ.get("TRITON_CACHE_DIR", "").endswith("triton_cache") else "default",
        "gpu_state": gpu_state(),
    }


def short_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text.splitlines()[0][:300] if text else type(exc).__name__


def is_compile_error(exc: BaseException) -> bool:
    if isinstance(exc, SyntaxError):
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    mod = type(exc).__module__ or ""
    return "CompilationError" in names or mod.startswith("triton.compiler")


def load_module(path: str, index: int):
    spec = importlib.util.spec_from_file_location(f"rek_bundle_{index}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bits_equal(torch, a, b) -> bool:
    return a.shape == b.shape and bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))


def output_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def profile_kernels(torch, fn, x) -> list:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(x)
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if getattr(e.device_type, "name", "") == "CUDA"})


def guard_checks(torch, mod) -> dict:
    unsupported = getattr(mod, "UnsupportedInput", None)
    cases = {
        "cpu_tensor": lambda: torch.zeros((2, 8), dtype=torch.float32),
        "float64": lambda: torch.zeros((2, 8), dtype=torch.float64, device="cuda"),
        "non_contiguous": lambda: torch.zeros((8, 4), dtype=torch.float32, device="cuda").t(),
        "rank3": lambda: torch.zeros((2, 2, 8), dtype=torch.float32, device="cuda"),
        "width_4097": lambda: torch.zeros((1, 4097), dtype=torch.float32, device="cuda"),
        "zero_rows": lambda: torch.zeros((0, 8), dtype=torch.float32, device="cuda"),
        "numpy_array": lambda: np.zeros((2, 8), dtype=np.float32),
    }
    out = {}
    for name, make in cases.items():
        try:
            mod.run(make())
            out[name] = "accepted"
        except Exception as exc:
            out[name] = "rejected" if unsupported is not None and isinstance(exc, unsupported) else f"other:{type(exc).__name__}"
    return out


def validate_bundle(torch, name, path, index, inputs, det_cases, det_repeats) -> tuple[dict, dict]:
    ev: dict = {"name": name, "status": "executed", "placement": "unverified_placement"}
    outputs: dict = {}
    t0 = time.perf_counter()
    try:
        mod = load_module(path, index)
    except Exception as exc:
        ev["status"] = "compile_error" if is_compile_error(exc) else "runtime_error"
        ev["error"] = short_error(exc)
        return ev, outputs
    ev["import_s"] = time.perf_counter() - t0
    kname = getattr(mod, "KERNEL_NAME", None)
    ev["kernel_name"] = kname
    ev["config"] = getattr(mod, "CONFIG", None)
    unsupported = getattr(mod, "UnsupportedInput", ())
    case_ids = list(inputs)
    first = True
    cases_ev: dict = {}
    for cid in case_ids:
        x_np = inputs[cid]
        x = torch.from_numpy(x_np).to("cuda")
        x_before = x.clone()
        try:
            t1 = time.perf_counter()
            y = mod.run(x)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t1
        except Exception as exc:
            if is_compile_error(exc):
                ev["status"] = "compile_error"
            elif unsupported and isinstance(exc, unsupported):
                ev["status"] = "unsupported"
            else:
                ev["status"] = "runtime_error"
            ev["error"] = short_error(exc)
            ev["failed_case"] = cid
            return ev, {}
        if first:
            ev["first_call_s"] = dt
            ev["first_call_case"] = cid
            first = False
        rec = {"returned_tensor": isinstance(y, torch.Tensor)}
        if rec["returned_tensor"]:
            rec["output_device"] = str(y.device)
            rec["device_ok"] = y.device == x.device and y.is_cuda
            rec["separate_storage"] = y.data_ptr() != x.data_ptr()
            rec["dtype"] = str(y.dtype)
            rec["shape"] = list(y.shape)
            host = y.detach().to("cpu").numpy()
        else:
            rec["device_ok"] = False
            rec["separate_storage"] = True
            host = np.asarray(y)
        rec["input_unchanged"] = bits_equal(torch, x, x_before)
        cases_ev[cid] = rec
        outputs[cid] = np.ascontiguousarray(host)
    ev["cases"] = cases_ev
    ev["all_device_ok"] = all(r["device_ok"] for r in cases_ev.values())
    ev["all_input_unchanged"] = all(r["input_unchanged"] for r in cases_ev.values())
    ev["all_separate_storage"] = all(r["separate_storage"] for r in cases_ev.values())
    probe = torch.from_numpy(inputs[case_ids[-1]]).to("cuda")
    try:
        names = profile_kernels(torch, mod.run, probe)
        ev["profiler_cuda_kernels"] = names
        ev["kernel_proof"] = bool(kname) and kname in names
    except Exception as exc:
        ev["profiler_error"] = short_error(exc)
        ev["kernel_proof"] = False
    det: dict = {}
    for cid in det_cases:
        if cid not in inputs:
            continue
        xd = torch.from_numpy(inputs[cid]).to("cuda")
        digests = []
        for _ in range(det_repeats):
            yd = mod.run(xd)
            torch.cuda.synchronize()
            digests.append(output_digest(yd.detach().to("cpu").numpy() if isinstance(yd, torch.Tensor) else np.asarray(yd)))
        det[cid] = {"repeats": det_repeats, "bitwise_equal": len(set(digests)) == 1, "sha256": digests[0]}
    ev["determinism"] = det
    ev["deterministic"] = bool(det) and all(d["bitwise_equal"] for d in det.values())
    ev["guards"] = guard_checks(torch, mod)
    if not ev["all_device_ok"]:
        ev["status"] = "integrity_error"
        ev["error"] = "cpu_substitution_or_non_tensor_output"
        return ev, {}
    if not ev["kernel_proof"]:
        ev["status"] = "integrity_error"
        ev["error"] = "custom_kernel_not_observed"
        return ev, {}
    if not (ev["all_input_unchanged"] and ev["all_separate_storage"]):
        ev["status"] = "integrity_error"
        ev["error"] = "input_mutated_or_aliased_output"
        return ev, {}
    ev["placement"] = "custom"
    return ev, outputs


def mode_validate(torch, triton, job_dir: str, job: dict) -> dict:
    with np.load(os.path.join(job_dir, job["inputs"])) as data:
        inputs = {cid: np.ascontiguousarray(data[key]) for cid, key in job["input_keys"].items()}
    result: dict = {"mode": "validate", "device": device_info(torch, triton), "bundles": {}, "output_keys": {}}
    arrays: dict = {}
    for index, (name, fname) in enumerate(sorted(job["bundles"].items())):
        subset = job.get("bundle_cases", {}).get(name)
        bundle_inputs = {cid: inputs[cid] for cid in subset} if subset else inputs
        ev, outs = validate_bundle(
            torch, name, os.path.join(job_dir, "bundles", fname), index, bundle_inputs,
            job.get("determinism_cases", []), int(job.get("determinism_repeats", 3)),
        )
        result["bundles"][name] = ev
        keys = {}
        for cid, arr in outs.items():
            key = f"o{len(arrays)}"
            arrays[key] = arr
            keys[cid] = key
        result["output_keys"][name] = keys
    np.savez_compressed(os.path.join(job_dir, "out", "outputs.npz"), **arrays)
    result["gpu_state_after"] = gpu_state()
    return result


def reference64(family: str, eps, x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    if family == "rms":
        y = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
    elif family == "l2":
        y = x / np.sqrt(np.sum(x * x, axis=1, keepdims=True) + eps)
    elif family == "rms_out":
        y = x / (np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + eps)
    elif family == "layer":
        d = x - np.mean(x, axis=1, keepdims=True)
        y = d / np.sqrt(np.mean(d * d, axis=1, keepdims=True) + eps)
    elif family == "softmax":
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        y = e / np.sum(e, axis=1, keepdims=True)
    elif family == "silu":
        y = x / (1.0 + np.exp(-x))
    elif family == "gelu_exact":
        y = 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    elif family == "gelu_tanh":
        y = 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))
    else:
        raise ValueError("unknown family")
    return y.astype(np.float32)


def eager_baseline(torch, family: str, eps):
    if family == "rms":
        return "torch_eager_rms_composite", lambda x: x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    if family == "l2":
        return "torch_eager_l2_composite", lambda x: x / torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)
    if family == "rms_out":
        return "torch_eager_rms_out_composite", lambda x: x / (torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True)) + eps)
    if family == "layer":
        def layer(x):
            d = x - torch.mean(x, dim=-1, keepdim=True)
            return d / torch.sqrt(torch.mean(d * d, dim=-1, keepdim=True) + eps)
        return "torch_eager_layer_composite", layer
    if family == "softmax":
        def softmax(x):
            e = torch.exp(x - torch.amax(x, dim=-1, keepdim=True))
            return e / torch.sum(e, dim=-1, keepdim=True)
        return "torch_eager_softmax_composite", softmax
    if family == "silu":
        return "torch_eager_silu_composite", lambda x: x * torch.sigmoid(x)
    if family == "gelu_exact":
        return "torch_eager_gelu_exact_composite", lambda x: 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))
    if family == "gelu_tanh":
        c = math.sqrt(2.0 / math.pi)
        return "torch_eager_gelu_tanh_composite", lambda x: 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x * x * x)))
    raise ValueError("unknown family")


def check_output(torch, y, expected: np.ndarray, x_device, tol) -> dict:
    atol, rtol = tol
    if not isinstance(y, torch.Tensor) or y.device != x_device:
        return {"pass": False, "reason": "placement"}
    a = y.detach().to("cpu").numpy().astype(np.float64)
    e = expected.astype(np.float64)
    if a.shape != e.shape:
        return {"pass": False, "reason": "shape"}
    if not np.all(np.isfinite(a)):
        return {"pass": False, "reason": "nonfinite"}
    norm = np.abs(a - e) / (atol + rtol * np.abs(e))
    return {"pass": bool(np.all(norm <= 1.0)), "max_norm_error": float(norm.max()), "max_abs_error": float(np.abs(a - e).max())}


def time_block(torch, fn, x, reps: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn(x)
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def bench_shape(torch, cand, base, family, eps, shape, job) -> dict:
    rows, width = shape
    rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
    x_np = rng.standard_normal((rows, width)).astype(np.float32)
    x = torch.from_numpy(x_np).to("cuda")
    x_before = x.clone()
    expected = reference64(family, eps, x_np)
    tol = job["tolerance"]
    rec: dict = {"shape": [rows, width], "timing_seed": job["timing_seed"]}
    t0 = time.perf_counter()
    y_c = cand(x)
    torch.cuda.synchronize()
    rec["cold_first_call_candidate_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_b = base(x)
    torch.cuda.synchronize()
    rec["first_call_baseline_s"] = time.perf_counter() - t0
    rec["verify_before"] = {"candidate": check_output(torch, y_c, expected, x.device, tol), "baseline": check_output(torch, y_b, expected, x.device, tol)}
    warm = int(job["warmup"])
    for fn in (cand, base):
        for _ in range(warm):
            fn(x)
        torch.cuda.synchronize()
    rec["warmup_calls"] = warm
    probe_reps = 50
    per_call = []
    for fn in (base, cand):
        ms = time_block(torch, fn, x, probe_reps)
        per_call.append(ms / probe_reps)
    faster_ms = max(min(per_call), 1e-6)
    target_ms = float(job["target_block_ms"])
    cap = int(job["rep_cap"])
    needed = math.ceil(target_ms / faster_ms)
    reps = max(1, min(cap, needed))
    rec["calibration"] = {"probe_reps": probe_reps, "per_call_ms": {"baseline": per_call[0], "candidate": per_call[1]}, "reps": reps, "needed": needed, "cap": cap}
    rec["timer_limited"] = needed > cap
    orders = ["AB"] * (int(job["pairs"]) // 2) + ["BA"] * (int(job["pairs"]) // 2)
    random.Random(int(job["order_seed"])).shuffle(orders)
    fns = {"A": ("baseline", base), "B": ("candidate", cand)}
    pairs = []
    for i, order in enumerate(orders):
        entry = {"pair": i, "order": order, "reps": reps, "t_utc_remote": utc_now()}
        for slot in order:
            label, fn = fns[slot]
            entry[f"{label}_ms"] = time_block(torch, fn, x, reps)
        pairs.append(entry)
    rec["pairs"] = pairs
    y_c = cand(x)
    y_b = base(x)
    torch.cuda.synchronize()
    rec["verify_after"] = {"candidate": check_output(torch, y_c, expected, x.device, tol), "baseline": check_output(torch, y_b, expected, x.device, tol)}
    rec["input_unchanged"] = bits_equal(torch, x, x_before)
    rec["logical_bytes_per_call_estimate"] = 2 * rows * width * 4
    return rec


def mode_bench(torch, triton, job_dir: str, job: dict) -> dict:
    ir = job["ir"]
    family = ir["family"]
    eps = ir["parameters"].get("epsilon")
    result: dict = {"mode": "bench", "device": device_info(torch, triton), "family": family, "epsilon": eps}
    idle_before = gpu_state()
    result["gpu_state_before"] = idle_before
    path = os.path.join(job_dir, "bundles", job["bundles"]["candidate"])
    t0 = time.perf_counter()
    mod = load_module(path, 0)
    result["candidate_import_s"] = time.perf_counter() - t0
    result["candidate_kernel_name"] = getattr(mod, "KERNEL_NAME", None)
    base_name, base = eager_baseline(torch, family, eps)
    result["baseline_name"] = base_name
    result["candidate_name"] = f"rek_triton_{family}::{result['candidate_kernel_name']}"
    result["allocation_policy"] = "both allocate a fresh output per call; candidate output is NaN-prefilled (one extra fill kernel)"
    result["shapes"] = [bench_shape(torch, mod.run, base, family, eps, s, job) for s in job["shapes"]]
    probe = torch.from_numpy(np.random.default_rng(0).standard_normal((4, 1024)).astype(np.float32)).to("cuda")
    try:
        names = profile_kernels(torch, mod.run, probe)
        result["profiler_cuda_kernels"] = names
        result["kernel_proof"] = result["candidate_kernel_name"] in names
        result["baseline_cuda_kernels"] = profile_kernels(torch, base, probe)
    except Exception as exc:
        result["profiler_error"] = short_error(exc)
        result["kernel_proof"] = False
    time.sleep(2.0)
    result["gpu_state_after"] = gpu_state()
    try:
        util = float(idle_before.get("utilization.gpu", "nan"))
    except ValueError:
        util = float("nan")
    result["contamination"] = not (util <= float(job.get("contamination_util_pct", 10.0)))
    return result


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("validate", "bench"):
        print("usage: gpu_runner.py validate|bench JOB_DIR", file=sys.stderr)
        return EXIT_CONTRACT
    mode, job_dir = argv[1], argv[2]
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    result_path = os.path.join(job_dir, "out", "result.json")
    result: dict = {"runner_pid": os.getpid(), "t_start_utc_remote": utc_now()}
    code = EXIT_OK
    try:
        with open(os.path.join(job_dir, "job.json"), "r", encoding="utf-8") as fh:
            job = json.load(fh)
        result["job_id"] = job.get("job_id")
        import torch
        import triton

        if not torch.cuda.is_available():
            result["status"] = "backend_unavailable"
            code = EXIT_BACKEND_UNAVAILABLE
        else:
            torch.cuda.set_device(0)
            body = mode_validate(torch, triton, job_dir, job) if mode == "validate" else mode_bench(torch, triton, job_dir, job)
            result.update(body)
            result["status"] = "ok"
    except Exception as exc:
        result["status"] = "runner_error"
        result["error"] = short_error(exc)
        result["traceback_tail"] = traceback.format_exc().splitlines()[-6:]
        code = EXIT_CONTRACT
    result["t_end_utc_remote"] = utc_now()
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, sort_keys=True, default=str)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

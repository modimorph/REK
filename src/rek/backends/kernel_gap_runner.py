"""Standalone T3c device-side runner: dumps Triton and Inductor kernel artifacts for gelu_tanh, and times single-change variants of the emitted kernel after a float64 correctness check."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_runner as g  # noqa: E402
import timing_v2_runner as t  # noqa: E402


def kernel_obj(mod):
    return getattr(mod, mod.KERNEL_NAME)


def launch_info(torch, triton, mod, x):
    rows, width = x.shape
    block = triton.next_power_of_2(width)
    y = torch.empty_like(x)
    warps = mod._num_warps(block)
    ck = kernel_obj(mod)[(rows,)](x, y, width, x.stride(0), BLOCK=block, num_warps=warps)
    torch.cuda.synchronize()
    return {
        "block": block,
        "num_warps": warps,
        "n_regs": getattr(ck, "n_regs", None),
        "n_spills": getattr(ck, "n_spills", None),
        "shared": getattr(ck, "metadata", None) and getattr(ck.metadata, "shared", None),
        "asm_keys": sorted(ck.asm.keys()),
    }, ck


def save_asm(ck, out_dir, tag):
    for key, val in ck.asm.items():
        if key in ("ttir", "ttgir", "llir", "ptx"):
            with open(os.path.join(out_dir, f"{tag}.{key}"), "w") as fh:
                fh.write(val if isinstance(val, str) else val.decode())
        elif key == "cubin":
            with open(os.path.join(out_dir, f"{tag}.cubin"), "wb") as fh:
                fh.write(val)


def sass_of(path):
    import triton
    root = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    tool = os.path.join(root, "nvdisasm")
    if not os.path.exists(tool):
        found = shutil.which("nvdisasm") or shutil.which("cuobjdump")
        if not found:
            return None
        tool = found
    r = subprocess.run([tool, "-c", path] if tool.endswith("nvdisasm") else [tool, "-sass", path], capture_output=True, text=True, timeout=60)
    return r.stdout + r.stderr


def mode_dump(torch, triton, job_dir, job):
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    mod = g.load_module(os.path.join(job_dir, "bundles", job["bundles"]["candidate"]), 0)
    base_name, base = g.eager_baseline(torch, "gelu_tanh", None)
    res = {"mode": "dump", "device": g.device_info(torch, triton), "shapes": []}
    for rows, width in job["shapes"]:
        x = torch.randn(rows, width, device="cuda")
        info, ck = launch_info(torch, triton, mod, x)
        tag = f"cand_{rows}x{width}"
        save_asm(ck, out_dir, tag)
        if os.path.exists(os.path.join(out_dir, tag + ".cubin")):
            s = sass_of(os.path.join(out_dir, tag + ".cubin"))
            if s:
                open(os.path.join(out_dir, tag + ".sass"), "w").write(s)
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        comp(x)
        torch.cuda.synchronize()
        res["shapes"].append({"shape": [rows, width], "candidate": info})
    cache = os.environ["TRITON_CACHE_DIR"]
    icache = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    dst = os.path.join(out_dir, "caches")
    os.makedirs(dst, exist_ok=True)
    for p in glob.glob(os.path.join(cache, "**", "*"), recursive=True):
        if os.path.isfile(p) and p.rsplit(".", 1)[-1] in ("ptx", "ttgir", "json", "cubin") and "triton_" in os.path.basename(p):
            shutil.copy(p, os.path.join(dst, os.path.basename(p)))
    for p in glob.glob(os.path.join(icache, "**", "*.py"), recursive=True):
        shutil.copy(p, os.path.join(dst, "inductor_" + os.path.basename(p)))
    for p in glob.glob(os.path.join(dst, "triton_*.cubin")):
        s = sass_of(p)
        if s:
            open(p[:-6] + ".sass", "w").write(s)
    res["cache_files"] = sorted(os.listdir(dst))
    return res


def mode_inductor(torch, triton, job_dir, job):
    from torch.profiler import ProfilerActivity, profile
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    mod = g.load_module(os.path.join(job_dir, "bundles", job["bundles"]["candidate"]), 0)
    base_name, base = g.eager_baseline(torch, "gelu_tanh", None)
    cache = os.environ["TRITON_CACHE_DIR"]
    os.makedirs(cache, exist_ok=True)
    res = {"mode": "inductor", "shapes": []}
    for rows, width in job["shapes"]:
        x = torch.randn(rows, width, device="cuda")
        before = set(os.listdir(cache))
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        comp(x)
        torch.cuda.synchronize()
        tag = f"{rows}x{width}"
        sub = os.path.join(out_dir, "ind_" + tag)
        os.makedirs(sub, exist_ok=True)
        for entry in sorted(set(os.listdir(cache)) - before):
            full = os.path.join(cache, entry)
            if os.path.isdir(full):
                shutil.copytree(full, os.path.join(sub, entry))
        for p in glob.glob(os.path.join(sub, "*", "triton_poi*.cubin")):
            s = sass_of(p)
            if s:
                open(p[:-6] + ".sass", "w").write(s)
        rec = {"shape": [rows, width]}
        for label, fn in (("compiled", comp), ("candidate", mod.run)):
            for _ in range(5):
                fn(x)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn(x)
                torch.cuda.synchronize()
            tp = os.path.join(sub, f"{label}.trace.json")
            prof.export_chrome_trace(tp)
            ev = [e for e in json.load(open(tp)).get("traceEvents", []) if e.get("cat") == "kernel"]
            rec[label] = [{"name": e["name"][:70], "grid": e["args"].get("grid"), "block": e["args"].get("block"), "regs": e["args"].get("registers per thread"), "dur_us": e.get("dur")} for e in ev]
            os.remove(tp)
        res["shapes"].append(rec)
    return res


def warm_gpu(torch, seconds):
    big = torch.randn(1 << 26, device="cuda")
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(20):
            big.mul_(1.0001)
        torch.cuda.synchronize()
    del big
    torch.cuda.synchronize()


def mode_variants(torch, triton, job_dir, job):
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    sampler = t.start_sampler(os.path.join(out_dir, "variants_trace.csv"))
    res = {"mode": "variants", "device": g.device_info(torch, triton)}
    time.sleep(float(job.get("settle_s", 0.0)))
    res["gpu_state_before"] = g.gpu_state()
    base_name, base = g.eager_baseline(torch, "gelu_tanh", None)
    mods = {n: g.load_module(os.path.join(job_dir, "bundles", rel), 0) for n, rel in job["bundles"].items()}
    res["correctness"] = {}
    for name, mod in mods.items():
        rec = []
        for rows, width in [tuple(s) for s in job["holdout_shapes"]]:
            rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
            x_np = rng.standard_normal((rows, width)).astype(np.float32) * 3.0
            x = torch.from_numpy(x_np).to("cuda")
            exp = g.reference64("gelu_tanh", None, x_np)
            ok = g.check_output(torch, mod.run(x), exp, x.device, job["tolerance"])
            y = mod.run(x).cpu().numpy().astype(np.float64)
            ok["max_abs_err_vs_f64"] = float(np.abs(y - exp.astype(np.float64)).max())
            ok["shape"] = [rows, width]
            rec.append(ok)
        res["correctness"][name] = rec
    res["timing"] = []
    for rows, width in job["shapes"]:
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x = torch.from_numpy(rng.standard_normal((rows, width)).astype(np.float32)).to("cuda")
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        comp(x)
        torch.cuda.synchronize()
        fns = {"compiled": comp}
        fns.update({n: m.run for n, m in mods.items()})
        warm_gpu(torch, float(job.get("warm_s", 3.0)))
        rounds = []
        for r in range(int(job.get("rounds", 3))):
            order = list(fns) if r % 2 == 0 else list(reversed(list(fns)))
            rounds.append({n: t.per_kernel_stats(torch, fns[n], x, int(job["calls"])) for n in order})
        res["timing"].append({"shape": [rows, width], "rounds": rounds})
    time.sleep(1.0)
    res["gpu_state_after"] = g.gpu_state()
    t.stop_sampler(sampler)
    return res


def check_family(torch, family, mods, job):
    out = {}
    for name, mod in mods.items():
        rec = []
        for scale in job["scales"]:
            for rows, width in [tuple(s) for s in job["holdout_shapes"]]:
                rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
                x_np = rng.standard_normal((rows, width)).astype(np.float32) * np.float32(scale)
                x = torch.from_numpy(x_np).to("cuda")
                exp = g.reference64(family, None, x_np)
                y_dev = mod.run(x)
                ok = g.check_output(torch, y_dev, exp, x.device, job["tolerance"])
                ok["max_abs_err_vs_f64"] = float(np.abs(y_dev.cpu().numpy().astype(np.float64) - exp).max())
                ok["shape"] = [rows, width]
                ok["scale"] = scale
                rec.append(ok)
        out[name] = rec
    return out


def time_family(torch, family, mods, job):
    base_name, base = g.eager_baseline(torch, family, None)
    rows_out = []
    for rows, width in job["shapes"]:
        rng = np.random.default_rng([int(job["timing_seed"]), rows, width])
        x = torch.from_numpy(rng.standard_normal((rows, width)).astype(np.float32)).to("cuda")
        torch._dynamo.reset()
        comp = torch.compile(base, dynamic=False)
        comp(x)
        torch.cuda.synchronize()
        fns = {"compiled": comp}
        fns.update({n: m.run for n, m in mods.items()})
        warm_gpu(torch, float(job.get("warm_s", 3.0)))
        rounds = []
        for r in range(int(job.get("rounds", 3))):
            order = list(fns) if r % 2 == 0 else list(reversed(list(fns)))
            rounds.append({n: t.per_kernel_stats(torch, fns[n], x, int(job["calls"])) for n in order})
        rows_out.append({"shape": [rows, width], "rounds": rounds})
    return rows_out


def mode_families(torch, triton, job_dir, job):
    out_dir = os.path.join(job_dir, "out")
    os.makedirs(out_dir, exist_ok=True)
    sampler = t.start_sampler(os.path.join(out_dir, "families_trace.csv"))
    res = {"mode": "families", "device": g.device_info(torch, triton)}
    time.sleep(float(job.get("settle_s", 0.0)))
    res["gpu_state_before"] = g.gpu_state()
    res["families"] = {}
    for family, rels in job["families"].items():
        mods = {n: g.load_module(os.path.join(job_dir, "bundles", rel), 0) for n, rel in rels.items()}
        res["families"][family] = {"correctness": check_family(torch, family, mods, job), "timing": time_family(torch, family, mods, job) if job.get("timing", True) else []}
    time.sleep(1.0)
    res["gpu_state_after"] = g.gpu_state()
    t.stop_sampler(sampler)
    return res


def main(argv):
    mode, job_dir = argv[1], argv[2]
    job = json.load(open(os.path.join(job_dir, "job.json")))
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    try:
        import torch
        import triton
        torch.cuda.set_device(0)
        result = {"dump": mode_dump, "variants": mode_variants, "inductor": mode_inductor, "families": mode_families}[mode](torch, triton, job_dir, job)
        result["status"] = "ok"
    except Exception as exc:
        result = {"status": "error", "error": g.short_error(exc), "trace": traceback.format_exc()[-3000:]}
    json.dump(result, open(os.path.join(job_dir, "out", "result.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

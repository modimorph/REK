"""Reproducible CPU benchmark of the previous per-element math.erf path against the native scipy.special path: raw ufunc, IR evaluate, real emitted v1 and v2 GELU, small and large batches, cold and steady cost."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from rek.contracts import make_ir
from rek.emit.cpu import render_cpu as render_v1
from rek.v2 import ir as IR
from rek.v2.emit_cpu import render_cpu as render_v2

SHAPES = [(1, 16), (1, 256), (1, 4096), (8, 4096), (64, 4096), (512, 4096)]
HIDE = "import sys\nsys.modules['scipy']=None\nsys.modules['scipy.special']=None\n"


def gelu_v2_graph():
    g = IR.Graph()
    x = g.input("x")
    inner = g.binary("add", g.const(1.0), g.unary("erf", g.binary("mul", x, g.const(1.0 / math.sqrt(2.0)))))
    return g, {"out": g.binary("mul", g.binary("mul", x, g.const(0.5)), inner)}, ("x",)


def old_v1_source() -> bytes | None:
    try:
        old = subprocess.run(["git", "show", "HEAD:src/rek/emit/cpu.py"], cwd=ROOT, capture_output=True, check=True).stdout
    except Exception:
        return None
    ns: dict = {"__name__": "rek.emit._cpu_prev"}
    exec(compile(old, "cpu_prev.py", "exec"), ns)
    return ns["render_cpu"](make_ir("gelu_exact", None))


def steady(fn, min_time=0.2, repeats=9):
    fn()
    n = 1
    while True:
        t = time.perf_counter()
        for _ in range(n):
            fn()
        if time.perf_counter() - t >= min_time / repeats or n >= 1 << 20:
            break
        n *= 2
    runs = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        runs.append((time.perf_counter() - t) / n)
    return statistics.median(runs) * 1e6


def cold_process(src_path: Path, shape, hide: bool, kind: str, trials: int):
    rows, width = shape
    prelude = HIDE if hide else ""
    if kind == "v1":
        call = "m.run(x)"
        make = f"x=np.random.default_rng(1).normal(size={shape}).astype('<f4')"
    else:
        call = "m.run(x=x)"
        make = f"x=np.random.default_rng(1).normal(size={shape}).astype('<f4')"
    code = (prelude + "import time\nt0=time.perf_counter()\nimport importlib.util\nimport numpy as np\n"
            f"s=importlib.util.spec_from_file_location('k',{str(src_path)!r})\nm=importlib.util.module_from_spec(s)\n"
            "t1=time.perf_counter()\ns.loader.exec_module(m)\nt2=time.perf_counter()\n"
            f"{make}\n{call}\nt3=time.perf_counter()\n{call}\nt4=time.perf_counter()\n"
            "print(t2-t1,t3-t2,t4-t3)\n")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tempfile.gettempdir()}
    vals = []
    for _ in range(trials):
        w0 = time.perf_counter()
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, check=True, env=env, cwd=tempfile.gettempdir()).stdout.split()
        vals.append((float(out[0]) * 1e3, float(out[1]) * 1e3, float(out[2]) * 1e3, (time.perf_counter() - w0) * 1e3))
    cols = list(zip(*vals))
    return {k: statistics.median(c) for k, c in zip(("module_load_ms", "first_call_ms", "second_call_ms", "process_wall_ms"), cols)}


def load_module(path: Path, name: str, hide: bool):
    import builtins
    import importlib.util
    saved = {k: v for k, v in sys.modules.items() if k == "scipy" or k.startswith("scipy.")}
    real = builtins.__import__

    def guarded(n, *a, **k):
        if hide and (n == "scipy" or n.startswith("scipy.")):
            raise ImportError("hidden")
        return real(n, *a, **k)

    if hide:
        builtins.__import__ = guarded
        for k in saved:
            del sys.modules[k]
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        builtins.__import__ = real
        sys.modules.update(saved)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-trials", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import scipy
    res = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "machine": platform.platform(), "cpu": platform.processor(), "steady_us": [], "cold": {}}
    tmp = Path(tempfile.mkdtemp(prefix="rek-erf-bench-"))
    v1_new, v1_old = tmp / "v1_new.py", tmp / "v1_old.py"
    v2_new = tmp / "v2_new.py"
    v1_new.write_bytes(render_v1(make_ir("gelu_exact", None)))
    old = old_v1_source()
    if old:
        v1_old.write_bytes(old)
    v2_new.write_bytes(render_v2(*gelu_v2_graph()))
    lanes = {
        "v1_gelu_previous": load_module(v1_old, "v1o", False).run if old else None,
        "v1_gelu_fallback_path": load_module(v1_new, "v1f", True).run,
        "v1_gelu_native": load_module(v1_new, "v1n", False).run,
    }
    m2f, m2n = load_module(v2_new, "v2f", True), load_module(v2_new, "v2n", False)
    v2lanes = {"v2_gelu_previous(=fallback)": m2f.run, "v2_gelu_native": m2n.run}
    for shape in SHAPES:
        x = np.ascontiguousarray(np.random.default_rng(7).normal(size=shape).astype("<f4"))
        row = {"shape": list(shape), "elements": int(np.prod(shape))}
        for k, fn in lanes.items():
            if fn and shape[0] <= 64:
                row[k] = round(steady(lambda: fn(x)), 2)
        for k, fn in v2lanes.items():
            row[k] = round(steady(lambda: fn(x=x)), 2)
        x64 = x.astype(np.float64)
        row["raw_erf_math_frompyfunc"] = round(steady(lambda: IR.erf_math(x64)), 2)
        IR._ERF_STATE.clear()
        row["raw_erf_scipy"] = round(steady(lambda: IR._erf(x64)), 2)
        g, roots, _ = gelu_v2_graph()
        IR._ERF_STATE.clear()
        row["ir_evaluate_native"] = round(steady(lambda: IR.evaluate(g, roots, {"x": x})), 2)
        saved = dict(IR._ERF_STATE)
        IR._ERF_STATE.update(fn=IR.erf_math, name="math.erf")
        row["ir_evaluate_previous"] = round(steady(lambda: IR.evaluate(g, roots, {"x": x})), 2)
        IR._ERF_STATE.clear()
        IR._ERF_STATE.update(saved)
        res["steady_us"].append(row)
    for label, path, kind, hide in (("v1_previous", v1_old, "v1", False), ("v1_fallback_path", v1_new, "v1", True), ("v1_native", v1_new, "v1", False),
                                    ("v2_fallback_path", v2_new, "v2", True), ("v2_native", v2_new, "v2", False)):
        if label == "v1_previous" and not old:
            continue
        for shape in ((1, 16), (64, 4096)):
            res["cold"][f"{label}@{shape[0]}x{shape[1]}"] = {k: round(v, 2) for k, v in cold_process(path, shape, hide, kind, args.cold_trials).items()}
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()

"""Paired CPU microbenchmark of the original (b61fa35) against the accelerated v1 emitted exact GELU, retaining every sample."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from rek.contracts import make_ir
from rek.emit.cpu import render_cpu

ORIGINAL_COMMIT = "d771ec14727edfcc4627a5044ffade3d4464ec5b"


def original_source() -> bytes:
    old = subprocess.run(["git", "show", f"{ORIGINAL_COMMIT}:src/rek/emit/cpu.py"], cwd=ROOT, capture_output=True, check=True).stdout
    ns: dict = {"__name__": "rek.emit._cpu_original"}
    exec(compile(old, "cpu_original.py", "exec"), ns)
    return ns["render_cpu"](make_ir("gelu_exact", None))


def load(source: bytes, name: str, directory: Path):
    path = directory / f"{name}.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def time_call(fn, x, inner):
    t = time.perf_counter()
    for _ in range(inner):
        fn(x)
    return (time.perf_counter() - t) / inner * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="rek-gelu-paired-"))
    sources = {"original": original_source(), "accelerated": render_cpu(make_ir("gelu_exact", None))}
    mods = {k: load(v, k, tmp) for k, v in sources.items()}
    backends = {"original": "math.erfc", "accelerated": getattr(mods["accelerated"], "ERF_BACKEND", None)}
    runs = {k: m.run for k, m in mods.items()}
    warm = np.random.default_rng(args.seed).normal(size=(args.rows, args.width)).astype("<f4")
    for fn in runs.values():
        fn(warm)
    root = np.random.SeedSequence(args.seed)
    samples = []
    for i, child in enumerate(root.spawn(args.pairs)):
        x = np.ascontiguousarray(np.random.default_rng(child).normal(size=(args.rows, args.width)).astype("<f4"))
        order = ["original", "accelerated"] if i % 2 == 0 else ["accelerated", "original"]
        us = {k: time_call(runs[k], x, args.inner) for k in order}
        samples.append({"pair": i, "order": order, "input_seed_entropy": int(child.entropy), "spawn_key": list(child.spawn_key),
                        "original_us": us["original"], "accelerated_us": us["accelerated"], "ratio_original_over_accelerated": us["original"] / us["accelerated"]})
    ratios = [s["ratio_original_over_accelerated"] for s in samples]
    summary = {
        "ratio_median": statistics.median(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
        "ratio_stdev": statistics.stdev(ratios) if len(ratios) > 1 else 0.0,
        "original_us_median": statistics.median(s["original_us"] for s in samples),
        "accelerated_us_median": statistics.median(s["accelerated_us"] for s in samples),
    }
    res = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.platform(), "args": vars(args),
           "source_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}, "runtime_backend": backends,
           "samples": samples, "summary": summary}
    text = json.dumps(res, indent=1)
    print(text if args.out is None else json.dumps({"summary": summary, "runtime_backend": backends}, indent=1))
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()

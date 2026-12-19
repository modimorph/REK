"""Mac-side driver for the T10c gelu_exact A/B job: runs the T9 erf-form kernel and the current-branch kernel, optionally a sign-split variant, in one invocation with correctness before timing and the compiled kernel as in-job control."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from rek.backends import elementwise_gap_driver as e
from rek.backends import remote_gpu as rg
from rek.backends import timing_v2_driver as d
from rek.contracts import TOLERANCES, make_ir
from rek.emit import triton_gpu as new_emitter

OLD_REF = "8d2f421~1"
WITNESS_BITS = [0xC122C6F6, 0xC1155AC1, 0xC0A00000, 0xC1000000, 0xC1200000, 0xC1500000, 0xC0000000, 0xBF800000, 0x3F800000, 0x40A00000, 0x41200000]
ERFC_LINE = "    y = 0.5 * x * libdevice.erfc(-x * 0.7071067811865476)\n"
SPLIT_LINES = (
    "    half_x = 0.5 * x\n"
    "    z = x * 0.7071067811865476\n"
    "    y = tl.where(x >= 0.0, half_x * (1.0 + libdevice.erf(z)), half_x * libdevice.erfc(-z))\n"
)


def old_emitter():
    src = subprocess.run(["git", "show", f"{OLD_REF}:src/rek/emit/triton_gpu.py"], capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "old_triton_gpu.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("old_triton_gpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_source(src: bytes) -> bytes:
    text = src.decode("utf-8")
    if ERFC_LINE not in text:
        raise ValueError("erfc line not found")
    return text.replace(ERFC_LINE, SPLIT_LINES).encode("utf-8")


def run(job_id: str, settle_s: float, calls: int, rounds: int, split: bool, timing: bool) -> dict:
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    (job_dir / "bundles").mkdir()
    old = old_emitter()
    ir = make_ir("gelu_exact", None)
    new_src = new_emitter.render_triton(ir)
    variants = {"old": old.render_triton(ir), "new": new_src}
    if split:
        variants["split"] = split_source(new_src)
    for name, src in variants.items():
        (job_dir / "bundles" / f"{name}_gelu_exact.py").write_bytes(src)
    xs = np.array(WITNESS_BITS, dtype=np.uint32).view(np.float32)
    truth = [0.5 * float(v) * math.erfc(-float(v) / math.sqrt(2.0)) for v in xs]
    job = {
        "witness_bits": WITNESS_BITS, "witness_truth": truth,
        "job_id": job_id, "families": {"gelu_exact": {n: f"{n}_gelu_exact.py" for n in variants}},
        "shapes": [list(s) for s in rg.BENCH_SHAPES], "holdout_shapes": e.SHAPES, "scales": e.SCALES,
        "timing_seed": rg.TIMING_SEED, "calls": calls, "rounds": rounds, "warm_s": 3.0, "timing": timing,
        "settle_s": settle_s, "tolerance": list(TOLERANCES["gpu"]),
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return d.execute(job_id, "families", "gelu_exact_ab_runner.py", 900, ("kernel_gap_runner.py", "gelu_exact_ab_runner.py"))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--correctness-only", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.job_id, a.settle_s, a.calls, a.rounds, a.split, not a.correctness_only)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "job_id": a.job_id, "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

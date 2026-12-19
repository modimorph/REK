"""Mac-side driver for the T9 elementwise job: runs the v1 per-row emitter and the flat-tiled emitter side by side for silu, gelu_exact and gelu_tanh, with correctness before timing and the compiled kernel as in-job control."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from rek.backends import remote_gpu as rg
from rek.backends import timing_v2_driver as d
from rek.contracts import TOLERANCES, make_ir
from rek.emit import triton_gpu as new_emitter

FAMILIES = ("gelu_exact", "gelu_tanh", "silu")
SCALES = [1.0, 30.0, 1000.0]
SHAPES = [[1, 1], [1, 7], [2, 127], [3, 77], [8, 513], [9, 129], [5, 4093], [17, 1021], [32, 2048], [63, 4096], [64, 4093], [64, 1], [1, 4096], [1, 1024], [16, 4096], [64, 4096]]
BASE_REF = "v2-expansion"


def old_emitter():
    src = subprocess.run(["git", "show", f"{BASE_REF}:src/rek/emit/triton_gpu.py"], capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.mkdtemp()) / "old_triton_gpu.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("old_triton_gpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(job_id: str, settle_s: float, calls: int, timing: bool) -> dict:
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    (job_dir / "bundles").mkdir()
    old = old_emitter()
    families = {}
    for fam in FAMILIES:
        ir = make_ir(fam, None)
        (job_dir / "bundles" / f"old_{fam}.py").write_bytes(old.render_triton(ir))
        (job_dir / "bundles" / f"flat_{fam}.py").write_bytes(new_emitter.render_triton(ir))
        families[fam] = {"old": f"old_{fam}.py", "flat": f"flat_{fam}.py"}
    job = {
        "job_id": job_id, "families": families, "shapes": [list(s) for s in rg.BENCH_SHAPES], "holdout_shapes": SHAPES,
        "scales": SCALES, "timing_seed": rg.TIMING_SEED, "calls": calls, "timing": timing, "settle_s": settle_s, "tolerance": list(TOLERANCES["gpu"]),
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return d.execute(job_id, "families", "kernel_gap_runner.py", 900, ("kernel_gap_runner.py",))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--correctness-only", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.job_id, a.settle_s, a.calls, not a.correctness_only)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "job_id": a.job_id, "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

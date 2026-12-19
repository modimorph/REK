"""Mac-side driver for the T3c kernel-gap jobs: packs dump and variant jobs and runs them through the v2 timing executor."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rek.backends import remote_gpu as rg
from rek.backends import timing_v2_driver as d
from rek.contracts import TOLERANCES

VARIANT_DIR = Path(__file__).resolve().parent / "kernel_gap_variants"
HOLDOUT = [[1, 1024], [16, 4096], [64, 4096], [3, 77], [8, 513], [32, 2048]]


def run_dump(job_id: str, mode: str = "dump") -> dict:
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    source, ir = d.candidate_source()
    names = d.write_bundle(job_dir, source)
    (job_dir / "job.json").write_text(json.dumps({"job_id": job_id, "bundles": names, "shapes": [list(s) for s in rg.BENCH_SHAPES]}))
    return d.execute(job_id, mode, "kernel_gap_runner.py", 900, ("kernel_gap_runner.py",))


def run_variants(job_id: str, names: list[str], settle_s: float, calls: int) -> dict:
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    source, ir = d.candidate_source()
    bundles = {"baseline": "baseline.py"}
    (job_dir / "bundles").mkdir()
    (job_dir / "bundles" / "baseline.py").write_bytes(source)
    for n in names:
        (job_dir / "bundles" / f"{n}.py").write_bytes((VARIANT_DIR / f"{n}.py").read_bytes())
        bundles[n] = f"{n}.py"
    job = {
        "job_id": job_id, "bundles": bundles, "shapes": [list(s) for s in rg.BENCH_SHAPES], "holdout_shapes": HOLDOUT,
        "timing_seed": rg.TIMING_SEED, "calls": calls, "settle_s": settle_s, "tolerance": list(TOLERANCES["gpu"]),
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return d.execute(job_id, "variants", "kernel_gap_runner.py", 900, ("kernel_gap_runner.py",))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dump", "variants", "inductor"))
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--calls", type=int, default=300)
    a = ap.parse_args(argv)
    res = run_dump(a.job_id, a.mode) if a.mode in ("dump", "inductor") else run_variants(a.job_id, [v for v in a.variants.split(",") if v], a.settle_s, a.calls)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "job_id": a.job_id, "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Mac-side driver for T3d: packs a fused residual RMSNorm timing job, runs it on the RTX 4090 over ssh and WSL, and stores raw evidence under runs/t3d."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rek.backends import remote_gpu as rg
from rek.backends import timing_v2_driver as d
from rek.contracts import TOLERANCES

BUNDLES = Path(__file__).resolve().parent / "t3d_bundles"
VARIANTS = {"w": {"eps": 1e-5, "has_b": False}, "wb": {"eps": 3.7e-6, "has_b": True}}
SHAPES = [[1, 4096], [16, 4096], [64, 4096], [256, 4096], [64, 8192]]
d.RUNS = rg.REPO_ROOT / "runs" / "t3d"


def run_fused(job_id: str, variant: str, order_seed: int, settle_s: float, calls: int, pairs: int) -> dict:
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    (job_dir / "bundles").mkdir()
    name = f"fused_rms_{variant}.py"
    (job_dir / "bundles" / name).write_bytes((BUNDLES / name).read_bytes())
    job = {
        "job_id": job_id, "variant": variant, "bundle": name, "shapes": SHAPES, "timing_seed": rg.TIMING_SEED, "order_seed": order_seed,
        "pairs": pairs, "warmup": 20, "target_block_ms": 5.0, "rep_cap": 10000, "tolerance": list(TOLERANCES["gpu"]),
        "contamination_util_pct": 10.0, "settle_s": settle_s, "warm_s": 3.0, "calls": calls, **VARIANTS[variant],
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return d.execute(job_id, "fused", "t3d_runner.py", 1500, ("t3d_runner.py",))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    ap.add_argument("--order-seed", type=int, default=rg.ORDER_SEED)
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=30)
    a = ap.parse_args(argv)
    res = run_fused(a.job_id, a.variant, a.order_seed, a.settle_s, a.calls, a.pairs)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "tb": res.get("traceback_tail"), "job_id": a.job_id, "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

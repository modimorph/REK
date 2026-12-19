"""Mac-side driver for T3e: packs a prefill-coverage and cold/warm timing job for the fused residual RMSNorm kernel, runs it on the RTX 4090 over ssh and WSL, and stores raw evidence under runs/t3e."""
from __future__ import annotations

import argparse
import json
import sys

from rek.backends import remote_gpu as rg
from rek.backends import t3d_driver as t3
from rek.backends import timing_v2_driver as d
from rek.contracts import TOLERANCES

d.RUNS = rg.REPO_ROOT / "runs" / "t3e"


def run_job(job_id, variant, order_seed, settle_s, rounds):
    root = d.fresh_root(job_id)
    job_dir = root / "job"
    (job_dir / "bundles").mkdir()
    name = f"fused_rms_{variant}.py"
    (job_dir / "bundles" / name).write_bytes((t3.BUNDLES / name).read_bytes())
    job = {
        "job_id": job_id, "variant": variant, "bundle": name, "shapes": t3.SHAPES, "timing_seed": rg.TIMING_SEED, "order_seed": order_seed,
        "tolerance": list(TOLERANCES["gpu"]), "settle_s": settle_s, "warm_s": 3.0, "rounds": rounds, **t3.VARIANTS[variant],
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return d.execute(job_id, "t3e", "t3e_runner.py", 1500, ("t3d_runner.py", "t3e_runner.py"))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--variant", choices=tuple(t3.VARIANTS), required=True)
    ap.add_argument("--order-seed", type=int, default=rg.ORDER_SEED)
    ap.add_argument("--settle-s", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=15)
    a = ap.parse_args(argv)
    res = run_job(a.job_id, a.variant, a.order_seed, a.settle_s, a.rounds)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "tb": res.get("traceback_tail"), "job_id": a.job_id, "coverage_all_pass": res.get("coverage_all_pass"), "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

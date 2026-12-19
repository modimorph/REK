"""Mac-side driver for the REK v2 timing runner: packs jobs, runs them on the configured device over ssh and WSL, and stores raw evidence under runs/t3."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

from rek.backends import remote_gpu as rg
from rek.contracts import TOLERANCES, make_ir, sha256_hex
from rek.emit.triton_gpu import render_triton

RUNNER_DIR = Path(__file__).resolve().parent
RUNS = rg.REPO_ROOT / "runs" / "t3"
FAMILY = "gelu_tanh"


def candidate_source() -> tuple[bytes, dict]:
    ir = make_ir(FAMILY)
    return render_triton(ir), ir


def write_bundle(job_dir: Path, source: bytes) -> dict:
    (job_dir / "bundles").mkdir(parents=True, exist_ok=True)
    (job_dir / "bundles" / "candidate.py").write_bytes(source)
    return {"candidate": "candidate.py"}


def bench_job(job_id: str, ir: dict, shapes, pairs: int, order_seed: int) -> dict:
    return {
        "job_id": job_id,
        "mode": "bench",
        "bundles": {"candidate": "candidate.py"},
        "candidate_label": "gelu_tanh",
        "ir": ir,
        "shapes": [list(s) for s in shapes],
        "timing_seed": rg.TIMING_SEED,
        "order_seed": order_seed,
        "pairs": pairs,
        "warmup": 20,
        "target_block_ms": 5.0,
        "rep_cap": 10000,
        "tolerance": list(TOLERANCES["gpu"]),
        "contamination_util_pct": 10.0,
    }


def validate_job_dir(job_dir: Path, source: bytes, cases: int = 24) -> None:
    write_bundle(job_dir, source)
    rng = np.random.default_rng(777)
    shapes = [(1, 1024), (16, 4096), (64, 4096), (3, 77), (8, 513), (32, 2048)]
    arrays, keys = {}, {}
    for i in range(cases):
        rows, width = shapes[i % len(shapes)]
        arrays[f"i{i}"] = rng.standard_normal((rows, width)).astype(np.float32) * 3.0
        keys[f"case{i}"] = f"i{i}"
    np.savez_compressed(job_dir / "inputs.npz", **arrays)
    job = {
        "job_id": "t3val", "mode": "validate", "bundles": {"candidate": "candidate.py"}, "inputs": "inputs.npz",
        "input_keys": keys, "determinism_cases": list(keys)[:3], "determinism_repeats": 3, "bundle_cases": {},
        "tolerance": list(TOLERANCES["gpu"]),
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))


def remote_script(cfg: dict, job_id: str, runner: str, mode: str) -> str:
    rd = cfg["remote_dir_wsl"].rstrip("/")
    job = f"{rd}/jobs/{job_id}"
    return "\n".join([
        "#!/bin/bash",
        "set -u",
        f'J="{job}"',
        'rm -rf "$J"',
        'mkdir -p "$J/out"',
        f'tar -xzf "{rd}/job_{job_id}.tgz" -C "$J"',
        'cd "$J"',
        'export TRITON_CACHE_DIR="$J/triton_cache"',
        'export TORCHINDUCTOR_CACHE_DIR="$J/inductor_cache"',
        'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/remote_start_utc"',
        f'"{cfg["python"]}" -I "$J/{runner}" {mode} "$J" > "$J/out/runner.log" 2>&1',
        'echo "$?" > "$J/out/exit_code"',
        'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/remote_end_utc"',
        f'tar -czf "{rd}/job_{job_id}_out.tgz" -C "$J" out',
        'exit 0',
        "",
    ])


def execute(job_id: str, mode: str, runner: str, timeout: float, extra_files: tuple[str, ...] = ()) -> dict:
    cfg = rg.load_config()
    root = RUNS / job_id
    job_dir = root / "job"
    for name in ("gpu_runner.py", "timing_v2_runner.py") + extra_files:
        shutil.copyfile(RUNNER_DIR / name, job_dir / name)
    tgz = root / f"job_{job_id}.tgz"
    tgz.write_bytes(rg._pack(job_dir))
    script = root / f"job_{job_id}.sh"
    script.write_bytes(remote_script(cfg, job_id, runner, mode).encode("utf-8"))
    host, rwin = cfg["ssh_host"], cfg["remote_dir_windows"].rstrip("/")
    identity = {"job_id": job_id, "mode": mode, "job_sha256": sha256_hex(tgz.read_bytes()), "mac_start_utc": rg.utc_now()}
    up = rg._run(["scp", "-q", str(tgz), str(script), f"{host}:{rwin}/"], 120)
    if up.returncode != 0:
        raise rg.BackendUnavailable(f"upload failed (exit {up.returncode})")
    distro = f" -d {cfg['distro']}" if cfg.get("distro") else ""
    cmd = f'& "{cfg["wsl_exe"]}"{distro} -- bash {cfg["remote_dir_wsl"].rstrip("/")}/job_{job_id}.sh; exit $LASTEXITCODE'
    run = rg._run(["ssh", host, cmd], timeout)
    identity["ssh_exit_code"] = run.returncode
    down = rg._run(["scp", "-q", f"{host}:{rwin}/job_{job_id}_out.tgz", str(root / "out.tgz")], 600)
    identity["download_exit_code"] = down.returncode
    identity["mac_end_utc"] = rg.utc_now()
    if down.returncode != 0:
        raise rg.BackendUnavailable("result download failed")
    with tarfile.open(root / "out.tgz", "r:gz") as tar:
        tar.extractall(root, filter="data")
    out = root / "out"
    for name in ("exit_code", "remote_start_utc", "remote_end_utc"):
        p = out / name
        identity[name] = p.read_text().strip() if p.is_file() else None
    (root / "identity.json").write_text(json.dumps(identity, sort_keys=True))
    result = json.loads((out / "result.json").read_text()) if (out / "result.json").is_file() else {"status": "missing_result"}
    result["job_identity"] = identity
    return result


def fresh_root(job_id: str) -> Path:
    root = RUNS / job_id
    if root.exists():
        shutil.rmtree(root)
    (root / "job").mkdir(parents=True)
    return root


def run_sample(job_id: str, seconds: int) -> dict:
    root = fresh_root(job_id)
    (root / "job" / "job.json").write_text(json.dumps({"job_id": job_id, "seconds": seconds}))
    return execute(job_id, "sample", "timing_v2_runner.py", seconds + 240)


def run_contam(job_id: str, reps: int, order_seed: int) -> dict:
    root = fresh_root(job_id)
    job_dir = root / "job"
    source, ir = candidate_source()
    validate_job_dir(job_dir / "val", source)
    write_bundle(job_dir / "bench", source)
    (job_dir / "bench" / "job.json").write_text(json.dumps(bench_job(job_id + "b", ir, [(1, 1024)], 4, rg.ORDER_SEED), sort_keys=True))
    (job_dir / "job.json").write_text(json.dumps({"job_id": job_id, "reps": reps, "order_seed": order_seed, "baseline_s": 30, "settle_s": 20}))
    return execute(job_id, "contam", "timing_v2_runner.py", 3000)


def run_ctxprobe(job_id: str, reps: int) -> dict:
    root = fresh_root(job_id)
    (root / "job" / "job.json").write_text(json.dumps({"job_id": job_id, "reps": reps, "baseline_s": 10, "settle_s": 8}))
    return execute(job_id, "ctxprobe", "timing_v2_runner.py", 900)


def run_bench2(job_id: str, order_seed: int, settle_s: float, pairs: int = 30) -> dict:
    root = fresh_root(job_id)
    job_dir = root / "job"
    source, ir = candidate_source()
    names = write_bundle(job_dir, source)
    job = bench_job(job_id, ir, rg.BENCH_SHAPES, pairs, order_seed)
    job.update({"mode": "bench2", "bundles": names, "settle_s": settle_s})
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return execute(job_id, "bench2", "timing_v2_runner.py", 1500)


def run_kernels(job_id: str, settle_s: float, calls: int) -> dict:
    root = fresh_root(job_id)
    job_dir = root / "job"
    source, ir = candidate_source()
    names = write_bundle(job_dir, source)
    job = bench_job(job_id, ir, rg.BENCH_SHAPES, 1, rg.ORDER_SEED)
    job.update({"mode": "kernels", "bundles": names, "settle_s": settle_s, "calls": calls})
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    return execute(job_id, "kernels", "timing_v2_runner.py", 900)


def run_loadprobe(job_id: str, seconds: int) -> dict:
    root = fresh_root(job_id)
    (root / "job" / "job.json").write_text(json.dumps({"job_id": job_id, "seconds": seconds}))
    return execute(job_id, "loadprobe", "timing_v2_runner.py", seconds + 300)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "contam", "bench2", "ctxprobe", "kernels", "loadprobe"))
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--order-seed", type=int, default=rg.ORDER_SEED)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--settle-s", type=float, default=0.0)
    args = ap.parse_args(argv)
    if args.mode == "sample":
        res = run_sample(args.job_id, args.seconds)
    elif args.mode == "ctxprobe":
        res = run_ctxprobe(args.job_id, args.reps)
    elif args.mode == "contam":
        res = run_contam(args.job_id, args.reps, args.order_seed)
    elif args.mode == "loadprobe":
        res = run_loadprobe(args.job_id, args.seconds)
    elif args.mode == "kernels":
        res = run_kernels(args.job_id, args.settle_s, args.calls)
    else:
        res = run_bench2(args.job_id, args.order_seed, args.settle_s)
    print(json.dumps({"status": res.get("status"), "error": res.get("error"), "job_id": args.job_id, "exit": res["job_identity"].get("exit_code")}))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

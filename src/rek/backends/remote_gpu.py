"""Mac-side REK GPU backend: packs a job (runner, kernel bundles, npz inputs), runs it on the configured remote device over ssh and WSL, and returns outputs plus job evidence."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rek.contracts import EXIT_BACKEND_UNAVAILABLE, TOLERANCES, ContractError, sha256_hex, validate_ir

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = Path(__file__).resolve().parent / "gpu_runner.py"
REQUIRED_KEYS = ("ssh_host", "remote_dir_windows", "remote_dir_wsl", "wsl_exe", "python")
OPTIONAL_KEYS = ("distro", "timeout_s")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_RE = re.compile(r'^[^"\';`$\n\r|&<>]+$')
TIMING_SEED = 20261215
ORDER_SEED = 1305
BENCH_SHAPES = ([1, 1024], [16, 4096], [64, 4096])


class BackendUnavailable(RuntimeError):
    exit_code = EXIT_BACKEND_UNAVAILABLE


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def config_path() -> Path:
    env = os.environ.get("REK_GPU_CONFIG")
    return Path(env) if env else REPO_ROOT / "private" / "gpu.json"


def load_config(path: Path | None = None) -> dict:
    path = path or config_path()
    if not path.is_file():
        raise BackendUnavailable("GPU backend not configured")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendUnavailable(f"GPU config unreadable: {type(exc).__name__}") from exc
    if not isinstance(cfg, dict) or any(k not in cfg for k in REQUIRED_KEYS):
        raise BackendUnavailable("GPU config missing required keys")
    extra = set(cfg) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS)
    if extra:
        raise BackendUnavailable("GPU config has unknown keys")
    for key in REQUIRED_KEYS + ("distro",):
        if key in cfg and (not isinstance(cfg[key], str) or not _SAFE_RE.match(cfg[key])):
            raise BackendUnavailable(f"GPU config value {key} is not a safe string")
    return cfg


def available() -> bool:
    try:
        load_config()
        return True
    except BackendUnavailable:
        return False


def _check_id(value: str, what: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ContractError(f"invalid {what}")
    return value


def _job_root(job_id: str) -> Path:
    root = REPO_ROOT / "runs" / "gpu-jobs" / job_id
    if root.exists():
        shutil.rmtree(root)
    (root / "job" / "bundles").mkdir(parents=True)
    return root


def _write_bundles(job_dir: Path, bundles: dict) -> dict:
    names = {}
    for name, source in bundles.items():
        _check_id(name, "bundle name")
        if not isinstance(source, (bytes, bytearray)):
            raise ContractError("bundle source must be bytes")
        fname = f"{name}.py"
        (job_dir / "bundles" / fname).write_bytes(bytes(source))
        names[name] = fname
    return names


def _remote_script(cfg: dict, job_id: str, mode: str) -> str:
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
        'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/remote_start_utc"',
        f'"{cfg["python"]}" -I "$J/gpu_runner.py" {mode} "$J" > "$J/out/runner.log" 2>&1 &',
        "PID=$!",
        'echo "$PID" > "$J/out/remote_pid"',
        'wait "$PID"',
        "RC=$?",
        'echo "$RC" > "$J/out/exit_code"',
        'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/remote_end_utc"',
        f'tar -czf "{rd}/job_{job_id}_out.tgz" -C "$J" out',
        'exit "$RC"',
        "",
    ])


def _pack(job_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(job_dir.rglob("*")):
            if path.is_file():
                info = tar.gettarinfo(str(path), arcname=str(path.relative_to(job_dir)))
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with path.open("rb") as fh:
                    tar.addfile(info, fh)
    return buf.getvalue()


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _execute(cfg: dict, job_id: str, mode: str, root: Path) -> dict:
    timeout = float(cfg.get("timeout_s", 450))
    job_dir = root / "job"
    shutil.copyfile(RUNNER_PATH, job_dir / "gpu_runner.py")
    tgz = root / f"job_{job_id}.tgz"
    tgz.write_bytes(_pack(job_dir))
    script = root / f"job_{job_id}.sh"
    script.write_bytes(_remote_script(cfg, job_id, mode).encode("utf-8"))
    host = cfg["ssh_host"]
    rwin = cfg["remote_dir_windows"].rstrip("/")
    identity = {"job_id": job_id, "mode": mode, "job_sha256": sha256_hex(tgz.read_bytes()), "mac_start_utc": utc_now()}
    up = _run(["scp", "-q", str(tgz), str(script), f"{host}:{rwin}/"], 120)
    if up.returncode != 0:
        identity.update({"stage": "upload", "exit_code": up.returncode, "mac_end_utc": utc_now()})
        raise BackendUnavailable(f"upload failed (exit {up.returncode})")
    distro = f" -d {cfg['distro']}" if cfg.get("distro") else ""
    remote_cmd = f'& "{cfg["wsl_exe"]}"{distro} -- bash {cfg["remote_dir_wsl"].rstrip("/")}/job_{job_id}.sh; exit $LASTEXITCODE'
    try:
        run = _run(["ssh", host, remote_cmd], timeout)
        identity["ssh_exit_code"] = run.returncode
    except subprocess.TimeoutExpired:
        identity["ssh_exit_code"] = None
        identity["timeout"] = True
    identity["download_attempts"] = []
    down = None
    for attempt in range(2):
        try:
            down = _run(["scp", "-q", f"{host}:{rwin}/job_{job_id}_out.tgz", str(root / "out.tgz")], float(cfg.get("download_timeout_s", 900)))
            identity["download_attempts"].append({"attempt": attempt + 1, "exit_code": down.returncode, "utc": utc_now()})
            if down.returncode == 0:
                break
        except subprocess.TimeoutExpired:
            identity["download_attempts"].append({"attempt": attempt + 1, "exit_code": None, "timeout": True, "utc": utc_now()})
            down = subprocess.CompletedProcess([], 124)
    identity["mac_end_utc"] = utc_now()
    if down.returncode != 0:
        identity["stage"] = "download"
        (root / "identity.json").write_text(json.dumps(identity, sort_keys=True))
        if identity.get("timeout"):
            raise TimeoutError("remote job timed out and produced no results")
        raise BackendUnavailable(f"result download failed (exit {down.returncode})")
    with tarfile.open(root / "out.tgz", "r:gz") as tar:
        tar.extractall(root, filter="data")
    out = root / "out"
    for name in ("remote_pid", "exit_code", "remote_start_utc", "remote_end_utc"):
        p = out / name
        identity[name] = p.read_text().strip() if p.is_file() else None
    identity["remote_exit_code"] = int(identity.pop("exit_code")) if identity.get("exit_code") not in (None, "") else None
    (root / "identity.json").write_text(json.dumps(identity, sort_keys=True))
    result_path = out / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {"status": "missing_result"}
    result["job_identity"] = identity
    result["local_job_dir"] = str(root)
    return result


def validate_on_gpu(job_id: str, bundles: dict, inputs: dict, determinism_cases: list | None = None, determinism_repeats: int = 3, bundle_cases: dict | None = None) -> tuple[dict, dict]:
    cfg = load_config()
    _check_id(job_id, "job id")
    if not bundles or not inputs:
        raise ContractError("need at least one bundle and one input")
    root = _job_root(job_id)
    job_dir = root / "job"
    names = _write_bundles(job_dir, bundles)
    arrays, keys = {}, {}
    for i, (cid, x) in enumerate(inputs.items()):
        _check_id(cid, "case id")
        if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 2:
            raise ContractError("inputs must be 2-D float32 arrays")
        arrays[f"i{i}"] = np.ascontiguousarray(x)
        keys[cid] = f"i{i}"
    np.savez_compressed(job_dir / "inputs.npz", **arrays)
    det = list(determinism_cases) if determinism_cases else list(inputs)[:3]
    subsets = {}
    for name, cids in (bundle_cases or {}).items():
        if name not in bundles or any(cid not in inputs for cid in cids):
            raise ContractError("bundle_cases must name known bundles and cases")
        subsets[name] = list(cids)
    job = {
        "job_id": job_id,
        "mode": "validate",
        "bundles": names,
        "inputs": "inputs.npz",
        "input_keys": keys,
        "determinism_cases": det,
        "determinism_repeats": int(determinism_repeats),
        "bundle_cases": subsets,
        "tolerance": list(TOLERANCES["gpu"]),
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    evidence = _execute(cfg, job_id, "validate", root)
    outputs: dict = {name: {} for name in bundles}
    npz = root / "out" / "outputs.npz"
    if npz.is_file():
        with np.load(npz) as data:
            for name, mapping in evidence.get("output_keys", {}).items():
                outputs[name] = {cid: np.array(data[key]) for cid, key in mapping.items()}
    evidence["bundle_sha256"] = {name: sha256_hex(bytes(src)) for name, src in bundles.items()}
    return outputs, evidence


def bench_on_gpu(job_id: str, name: str, source_bytes: bytes, ir: dict, shapes=BENCH_SHAPES, pairs: int = 30, warmup: int = 20, target_block_ms: float = 5.0, rep_cap: int = 10000) -> dict:
    cfg = load_config()
    _check_id(job_id, "job id")
    _check_id(name, "bundle name")
    ir = validate_ir(ir)
    if pairs % 2 or pairs < 2 or warmup < 20:
        raise ContractError("pairs must be even and warmup at least 20")
    root = _job_root(job_id)
    job_dir = root / "job"
    names = _write_bundles(job_dir, {"candidate": source_bytes})
    job = {
        "job_id": job_id,
        "mode": "bench",
        "bundles": names,
        "candidate_label": name,
        "ir": ir,
        "shapes": [list(s) for s in shapes],
        "timing_seed": TIMING_SEED,
        "order_seed": ORDER_SEED,
        "pairs": pairs,
        "warmup": warmup,
        "target_block_ms": target_block_ms,
        "rep_cap": rep_cap,
        "tolerance": list(TOLERANCES["gpu"]),
        "contamination_util_pct": 10.0,
    }
    (job_dir / "job.json").write_text(json.dumps(job, sort_keys=True))
    records = _execute(cfg, job_id, "bench", root)
    records["candidate_sha256"] = sha256_hex(bytes(source_bytes))
    records["candidate_label"] = name
    return records

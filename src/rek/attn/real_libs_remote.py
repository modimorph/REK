"""Mac-side driver: ships src/rek/attn and the Triton device test to the configured GPU host, runs real-library identification and the device tests there, and fetches the JSON results."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from rek.backends.remote_gpu import REPO_ROOT, load_config

JOB_ID = "attn-real-libs"


def _tar() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(REPO_ROOT / "src" / "rek" / "attn", arcname="src/rek/attn", filter=lambda i: None if "__pycache__" in i.name else i)
        init = REPO_ROOT / "src" / "rek" / "__init__.py"
        tar.add(init, arcname="src/rek/__init__.py")
        tar.add(REPO_ROOT / "tests" / "attn" / "test_attn_emit_triton.py", arcname="test_attn_emit_triton.py")
    return buf.getvalue()


def _script(cfg: dict, mode: str) -> str:
    rd = cfg["remote_dir_wsl"].rstrip("/")
    j = f"{rd}/jobs/{JOB_ID}"
    py = cfg["python"]
    runner = {
        "real": f"{py} -I -c \"import sys;sys.path.insert(0,'{j}/src');from rek.attn.real_libs import main;main('{j}/out/real.json')\"",
        "device": f"{py} -I -c \"import sys;sys.path.insert(0,'{j}/src');from rek.attn.device_tests import main;main('{j}/test_attn_emit_triton.py','{j}/out/device.json')\"",
    }[mode]
    return "\n".join(["#!/bin/bash", "set -u", f'J="{j}"', 'rm -rf "$J"', 'mkdir -p "$J/out"',
                      f'tar -xzf "{rd}/job_{JOB_ID}.tgz" -C "$J"', 'cd "$J"', 'export TRITON_CACHE_DIR="$J/triton_cache"',
                      'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/start_utc"', f"{runner} > \"$J/out/{mode}.log\" 2>&1",
                      'echo $? > "$J/out/exit_code"', 'date -u +%Y-%m-%dT%H:%M:%SZ > "$J/out/end_utc"',
                      f'tar -czf "{rd}/job_{JOB_ID}_out.tgz" -C "$J" out', ""])


def main(mode: str, dest: str) -> None:
    cfg = load_config()
    dest_dir = Path(dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "job.tgz").write_bytes(_tar())
    (dest_dir / "job.sh").write_text(_script(cfg, mode))
    host, rwin, rwsl = cfg["ssh_host"], cfg["remote_dir_windows"].rstrip("/"), cfg["remote_dir_wsl"].rstrip("/")
    subprocess.run(["scp", "-q", str(dest_dir / "job.tgz"), f"{host}:{rwin}/job_{JOB_ID}.tgz"], check=True, timeout=120)
    subprocess.run(["scp", "-q", str(dest_dir / "job.sh"), f"{host}:{rwin}/job_{JOB_ID}.sh"], check=True, timeout=120)
    distro = f" -d {cfg['distro']}" if cfg.get("distro") else ""
    cmd = f'& "{cfg["wsl_exe"]}"{distro} -- bash {rwsl}/job_{JOB_ID}.sh; exit $LASTEXITCODE'
    run = subprocess.run(["ssh", host, cmd], capture_output=True, text=True, timeout=float(cfg.get("timeout_s", 450)))
    subprocess.run(["scp", "-q", f"{host}:{rwin}/job_{JOB_ID}_out.tgz", str(dest_dir / "out.tgz")], check=True, timeout=300)
    with tarfile.open(dest_dir / "out.tgz") as tar:
        tar.extractall(dest_dir, filter="data")
    print(json.dumps({"ssh_exit": run.returncode, "files": sorted(p.name for p in (dest_dir / "out").iterdir())}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

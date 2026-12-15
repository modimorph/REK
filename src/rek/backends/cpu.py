"""Run an emitted CPU module in a fresh isolated `python -I` subprocess inside an empty temp directory, exchanging arrays as npz files and refusing results if REK or custodian modules were imported."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

FORBIDDEN_PREFIXES = ("rek", "custodian", "fixtures")

_RUNNER = r'''
import importlib.util, json, sys, traceback
import numpy as np
status = {"ok": False}
try:
    spec = importlib.util.spec_from_file_location("rek_emitted_kernel", "kernel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with np.load("inputs.npz", allow_pickle=False) as data:
        inputs = {k: data[k] for k in data.files}
    outputs = {}
    for name in sorted(inputs):
        x = np.ascontiguousarray(inputs[name])
        outputs[name] = mod.run(x)
    np.savez("outputs.npz", **outputs)
    status["ok"] = True
except Exception as exc:
    status["error"] = type(exc).__name__
    status["message"] = str(exc)[:500]
forbidden = %r
status["forbidden_imports"] = sorted(m for m in sys.modules if m.split(".")[0] in forbidden)
with open("status.json", "w") as fh:
    json.dump(status, fh)
'''


class CpuBackendError(RuntimeError):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


def run_cpu_module(source_path, inputs: dict[str, np.ndarray], timeout: float = 120.0) -> dict[str, np.ndarray]:
    source_path = Path(source_path)
    tmp = Path(tempfile.mkdtemp(prefix="rek-cpu-"))
    try:
        shutil.copyfile(source_path, tmp / "kernel.py")
        np.savez(tmp / "inputs.npz", **inputs)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp)}
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", _RUNNER % (FORBIDDEN_PREFIXES,)], cwd=tmp, env=env,
                                  capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise CpuBackendError("timeout", f"exceeded {timeout} s") from None
        status_path = tmp / "status.json"
        if not status_path.exists():
            raise CpuBackendError("runtime_error", proc.stderr.decode("utf-8", "replace")[-500:])
        status = json.loads(status_path.read_text())
        if status["forbidden_imports"]:
            raise CpuBackendError("integrity_error", "module imported " + ",".join(status["forbidden_imports"]))
        if not status["ok"]:
            raise CpuBackendError("runtime_error", f"{status.get('error')}: {status.get('message')}")
        with np.load(tmp / "outputs.npz", allow_pickle=False) as data:
            return {k: np.array(data[k]) for k in data.files}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

"""Helpers for REK v2 tests: the dev oracle command and a fresh-process CPU module runner."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ORACLE_CMD = [sys.executable, "-I", "-m", "rek.v2.dev_oracle"]

_RUNNER = """
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("m", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
data = dict(np.load(sys.argv[2]))
out = m.run(**data)
np.savez(sys.argv[3], **out)
"""


def run_module_fresh(src: bytes, inputs: dict) -> dict:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        (p / "mod.py").write_bytes(src)
        np.savez(p / "in.npz", **inputs)
        subprocess.run([sys.executable, "-I", "-c", _RUNNER, str(p / "mod.py"), str(p / "in.npz"), str(p / "out.npz")], check=True, cwd=d, capture_output=True, timeout=120)
        return dict(np.load(p / "out.npz"))

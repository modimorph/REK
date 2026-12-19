"""Runs the Triton emitter device tests of tests/attn/test_attn_emit_triton.py without pytest, for hosts that lack it; prints per-case pass or fail."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import traceback
import types
from pathlib import Path


def _install_pytest_stub():
    stub = types.ModuleType("pytest")

    def parametrize(argname, values):
        def deco(fn):
            fn._cases = list(values)
            return fn
        return deco

    def skipif(cond, reason=""):
        return lambda fn: fn

    stub.mark = types.SimpleNamespace(parametrize=parametrize, skipif=skipif)
    sys.modules["pytest"] = stub


def main(test_file, out_path):
    _install_pytest_stub()
    loaded = importlib.util.spec_from_file_location("t_emit_triton", test_file)
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    results = []
    for name in ("test_triton_source_parses", "test_triton_kernel_matches_reference"):
        fn = getattr(module, name)
        for idx, spec in enumerate(fn._cases):
            try:
                if name == "test_triton_source_parses":
                    fn(spec)
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        fn(spec, Path(tmp))
                results.append({"test": name, "case": idx, "result": "pass"})
            except Exception:
                results.append({"test": name, "case": idx, "result": "fail", "trace": traceback.format_exc()[-800:]})
    Path(out_path).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

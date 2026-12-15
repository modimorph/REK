"""Review-01 checks for emitter numerics, emitted-code safety and committed-file hygiene."""
import copy
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodian import challenge, reference
from rek.contracts import FAMILIES, NORM_FAMILIES, ContractError, compare, make_ir, validate_ir
from rek.emit.cpu import render_cpu
from rek.emit.triton_gpu import render_triton

PROBE = textwrap.dedent('''
    import importlib.util, json, sys
    import numpy as np
    spec = importlib.util.spec_from_file_location("k", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    y = m.run(np.ascontiguousarray(np.linspace(-3, 3, 33, dtype=np.float32).reshape(3, 11)))
    bad = sorted(n for n in sys.modules if n.split(".")[0] in ("rek", "custodian", "torch", "triton", "fixtures"))
    print(json.dumps({"bad": bad, "dtype": str(y.dtype), "shape": list(y.shape)}))
''')


def ir_for(family, eps=1.3e-5):
    return make_ir(family, eps if family in NORM_FAMILIES else None)


@pytest.mark.parametrize("family", FAMILIES)
def test_emitted_cpu_runs_isolated_without_rek_or_custodian(family, tmp_path):
    kernel = tmp_path / "kernel_cpu.py"
    kernel.write_bytes(render_cpu(ir_for(family)))
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", str(probe), str(kernel)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res == {"bad": [], "dtype": "float32", "shape": [3, 11]}


@pytest.mark.parametrize("mutation", [
    ("family", "rms'\nimport os\n#"),
    ("family", "rms\"); __import__('os')#"),
    ("epsilon", "1e-5); import os; (1"),
    ("epsilon", float("nan")),
    ("epsilon", True),
    ("epsilon", 0),
    ("extra", "x"),
])
def test_ir_values_cannot_reach_templates(mutation):
    key, value = mutation
    ir = copy.deepcopy(make_ir("rms", 1.3e-5))
    if key == "epsilon":
        ir["parameters"]["epsilon"] = value
    else:
        ir[key] = value
    for render in (render_cpu, render_triton):
        with pytest.raises(ContractError):
            render(ir)


@pytest.mark.parametrize("family", FAMILIES)
def test_cpu_emitter_matches_reference_off_holdout_extremes(family):
    rng = np.random.default_rng(11)
    w = 4096
    inputs = [
        4000.0 + rng.integers(-3, 4, (9, w)) * 2.0 ** -11,
        np.where(rng.random((9, w)) < 0.01, 4096.0, 1e-6) * rng.choice([-1.0, 1.0], (9, w)),
        rng.standard_normal((9, w)) * 3e-4,
        np.full((9, w), -4096.0),
    ]
    eps_values = (1e-7, 1e-3) if family in NORM_FAMILIES else (None,)
    ns = {}
    for eps in eps_values:
        exec(render_cpu(make_ir(family, eps)).decode("utf-8"), ns)
        params = {"epsilon": eps} if eps is not None else {}
        for x in inputs:
            x = np.ascontiguousarray(x.astype(np.float32))
            res = compare(reference.apply(family, params, x), ns["run"](x), "cpu")
            assert res["pass"] and res["max_norm_error"] < 0.01, res


@pytest.mark.parametrize("family", NORM_FAMILIES)
def test_small_scale_class_detects_epsilon_error_of_1e_4(family):
    rng = np.random.default_rng(3)
    scales = np.exp(rng.uniform(np.log(1e-8), np.log(1e-2), (64, 1)))
    x = np.ascontiguousarray((rng.standard_normal((64, 128)) * scales).astype(np.float32))
    for eps in (1e-7, 1e-5, 1e-3):
        ref = reference.apply(family, {"epsilon": eps}, x)
        assert compare(ref, reference.apply(family, {"epsilon": eps * (1 + 1e-6)}, x), "cpu")["pass"]
        assert not compare(ref, reference.apply(family, {"epsilon": eps * (1 + 1e-4)}, x), "cpu")["pass"]


def test_ir_rejects_float_rank():
    ir = copy.deepcopy(make_ir("rms", 1.3e-5))
    ir["input"]["rank"] = 2.0
    with pytest.raises(ContractError):
        validate_ir(ir)


def test_triton_wrapper_guards_row_count():
    src = render_triton(make_ir("rms", 1.3e-5)).decode("utf-8")
    assert re.search(r"rows\s*>\s*(MAX_ROWS|64)", src)


def test_public_challenge_has_no_absolute_private_path(tmp_path):
    private = tmp_path / "private_state"
    pub = challenge.create_dev(private, tmp_path / "pub", [{"family": "rms", "params": {"epsilon": 1.3e-5}}, "softmax"], 5)
    text = json.dumps(pub)
    assert str(private) not in text and str(tmp_path) not in text


def test_tracked_files_name_no_host_alias_or_local_path():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    pattern = re.compile(r"ssh pc|~/ft/|/Users/|100\.\d+\.\d+\.\d+")
    allowed = {"tests/backend/test_triton_emit_cpu.py", "tests/review/test_review_numerics.py"}
    hits = []
    for name in names:
        path = ROOT / name
        if name in allowed or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{name}: {m.group(0)}" for m in pattern.finditer(text)]
    assert hits == []

"""Emitter tests: reproducible source bytes, standalone isolated execution matching the dev oracle across widths, forbidden-import detection and layout rejection."""
import importlib.util
import sys

import numpy as np
import pytest

from fixtures.dev.fixture_oracle import reference
from rek.backends.cpu import CpuBackendError, run_cpu_module
from rek.contracts import FAMILIES, NORM_FAMILIES, compare, make_ir
from rek.emit.cpu import render_cpu

EPS = {"rms": 1.37e-7, "layer": 9.43e-4, "l2": 6.07e-6, "rms_out": 3.14e-5}
WIDTHS = [1, 2, 3, 7, 31, 32, 33, 127, 128, 129, 511, 1024, 4095, 4096]


def ir_for(fam):
    return make_ir(fam, EPS.get(fam))


def case_for(fam):
    c = {"kind": "family", "family": fam}
    if fam in NORM_FAMILIES:
        c["epsilon"] = EPS[fam]
    return c


def inputs_for(seed=11):
    rng = np.random.default_rng(seed)
    out = {}
    for w in WIDTHS:
        for rows in (1, 9):
            x = rng.normal(size=(rows, w))
            if rows == 9:
                x[1] = 0.0
                x[2] = -1.5
                x[3] *= 1e-4
                x[4] *= 1e-7
                x[5] = rng.uniform(-8, 8, size=w)
                x[6] = rng.uniform(-256, 256, size=w)
                x[7] = 1.0 + rng.uniform(-1e-3, 1e-3, size=w)
                x[8, rng.integers(0, w)] = 32.0
            out[f"w{w}_r{rows}"] = np.ascontiguousarray(x.astype(np.float32))
    return out


def load_module(src: bytes, tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location(f"emitted_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reproducible_source_bytes():
    for fam in FAMILIES:
        a, b = render_cpu(ir_for(fam)), render_cpu(ir_for(fam))
        assert a == b
        text = a.decode()
        assert "import rek" not in text and "custodian" not in text and "#" not in text
        assert "open(" not in text and "subprocess" not in text
        if fam in NORM_FAMILIES:
            assert f"EPSILON = {EPS[fam]!r}" in text
    assert render_cpu(make_ir("rms", 1e-5)) != render_cpu(make_ir("rms", 1.0000001e-5))


@pytest.mark.parametrize("fam", FAMILIES)
def test_standalone_matches_dev_oracle_across_widths(fam, tmp_path):
    path = tmp_path / f"{fam}.py"
    path.write_bytes(render_cpu(ir_for(fam)))
    xs = inputs_for()
    outs = run_cpu_module(path, xs)
    assert set(outs) == set(xs)
    for name, x in xs.items():
        res = compare(reference(case_for(fam), x), outs[name], "cpu")
        assert res["pass"], (fam, name, res)


def test_backend_detects_forbidden_import(tmp_path):
    bad = tmp_path / "bad.py"
    pkg = tmp_path / "rek"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    bad.write_text(f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\nimport rek\n\ndef run(x):\n    return x\n")
    with pytest.raises(CpuBackendError) as ei:
        run_cpu_module(bad, {"a": np.zeros((1, 2), dtype=np.float32)})
    assert ei.value.kind == "integrity_error"


def test_backend_runs_isolated_without_rek_on_path(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sys\nimport numpy as np\n\ndef run(x):\n    assert sys.flags.isolated == 1\n"
                     "    assert not any(m.split('.')[0] == 'rek' for m in sys.modules)\n    return x * np.float32(2)\n")
    out = run_cpu_module(probe, {"a": np.ones((2, 3), dtype=np.float32)})
    assert np.array_equal(out["a"], np.full((2, 3), 2.0, dtype=np.float32))
    assert "rek" in sys.modules


def test_invalid_layout_rejected(tmp_path):
    mod = load_module(render_cpu(ir_for("rms")), tmp_path, "rms_guard")
    base = np.ones((4, 8), dtype=np.float32)
    bad = [
        np.asfortranarray(base),
        base[:, ::2],
        base.astype(np.float64),
        base.astype(">f4"),
        base.reshape(1, 4, 8),
        base.reshape(-1),
        np.ones((1, 4097), dtype=np.float32),
        np.ones((65, 2), dtype=np.float32),
    ]
    for x in bad:
        with pytest.raises(ValueError):
            mod.run(x)
    with pytest.raises(TypeError):
        mod.run([[1.0, 2.0]])
    out = mod.run(base)
    assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"] and out.shape == base.shape


def test_changed_shapes_and_input_unchanged(tmp_path):
    mod = load_module(render_cpu(ir_for("layer")), tmp_path, "layer_shapes")
    rng = np.random.default_rng(3)
    for shape in [(1, 1), (9, 33), (2, 4096), (64, 7)]:
        x = rng.normal(size=shape).astype(np.float32)
        before = x.copy()
        y = mod.run(x)
        assert y.shape == shape and np.array_equal(x, before) and not np.shares_memory(x, y)

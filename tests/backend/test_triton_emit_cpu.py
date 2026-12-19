"""CPU-side tests for the Triton emitter, the remote GPU client config gate and the runner's standalone helpers."""
import ast
import json

import numpy as np
import pytest

from fixture64 import make_class, reference
from rek.backends import gpu_runner, remote_gpu
from rek.contracts import EXIT_BACKEND_UNAVAILABLE, ContractError, make_ir
from rek.emit.triton_gpu import TRITON_FAMILIES, epsilon_literal, render_triton

NORM = ("rms", "l2", "layer", "rms_out")


def ir_for(family, eps=1.3e-5):
    return make_ir(family, eps if family in NORM else None)


@pytest.mark.parametrize("family", TRITON_FAMILIES)
def test_source_is_deterministic_and_parses(family):
    a = render_triton(ir_for(family))
    b = render_triton(ir_for(family))
    assert a == b
    tree = ast.parse(a.decode("utf-8"))
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert {f"rek_{family}_kernel", "run", "UnsupportedInput"} <= names
    assert f'KERNEL_NAME = "rek_{family}_kernel"'.encode() in a


@pytest.mark.parametrize("family", TRITON_FAMILIES)
def test_source_has_no_forbidden_constructs(family):
    src = render_triton(ir_for(family)).decode("utf-8")
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports == {"torch", "triton", "triton.language", "triton.language.extra"}
    for token in ("open(", "eval(", "exec(", "__import__", "subprocess", "numpy", "custodian", "oracle", "torch.sqrt", "torch.mean", "torch.exp"):
        assert token not in src
    config = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CONFIG":
            config = ast.literal_eval(node.value)
    assert config["family"] == family and config["max_width"] == 4096


def test_epsilon_literal_is_exact_repr():
    src = render_triton(make_ir("rms", 1.3e-5)).decode()
    assert "mean_sq + 1.3e-05" in src
    eps = 0.000013127000000000001
    assert epsilon_literal(eps) == repr(eps)
    assert float(epsilon_literal(eps)) == eps


def test_epsilon_placement_differs_per_family():
    rms = render_triton(make_ir("rms", 2e-4)).decode()
    out = render_triton(make_ir("rms_out", 2e-4)).decode()
    l2 = render_triton(make_ir("l2", 2e-4)).decode()
    assert "tl.sqrt_rn(mean_sq + 0.0002)" in rms
    assert "tl.sqrt_rn(mean_sq) + 0.0002" in out
    assert "tl.sqrt_rn(sum_sq + 0.0002)" in l2


def test_different_epsilon_changes_bytes():
    assert render_triton(make_ir("rms", 1e-5)) != render_triton(make_ir("rms", 2e-5))


@pytest.mark.parametrize("bad", [
    lambda ir: ir["parameters"].update(epsilon=1e-2),
    lambda ir: ir["parameters"].update(epsilon=True),
    lambda ir: ir["parameters"].update(epsilon=1),
    lambda ir: ir["parameters"].update(epsilon=float("nan")),
    lambda ir: ir.update(family="rms\nimport os"),
    lambda ir: ir.update(family="unknown"),
    lambda ir: ir.update(axis=0),
    lambda ir: ir.update(extra="x"),
    lambda ir: ir["parameters"].update(gain=1.0),
])
def test_rejects_bad_ir(bad):
    ir = make_ir("rms", 1e-5)
    bad(ir)
    with pytest.raises(ContractError):
        render_triton(ir)


def test_rejects_activation_with_parameter():
    ir = make_ir("silu")
    ir["parameters"] = {"epsilon": 1e-5}
    with pytest.raises(ContractError):
        render_triton(ir)


def test_epsilon_literal_rejects_non_float():
    for v in (1, True, float("inf"), -1e-5, "1e-5"):
        with pytest.raises(ContractError):
            epsilon_literal(v)


def test_missing_config_is_backend_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("REK_GPU_CONFIG", str(tmp_path / "absent.json"))
    assert remote_gpu.available() is False
    with pytest.raises(remote_gpu.BackendUnavailable) as err:
        remote_gpu.validate_on_gpu("j1", {"a": b""}, {"c": np.zeros((1, 1), np.float32)})
    assert err.value.exit_code == EXIT_BACKEND_UNAVAILABLE == 3


@pytest.mark.parametrize("cfg", [
    {"ssh_host": "h"},
    {"ssh_host": "h; rm -rf /", "remote_dir_windows": "C:/x", "remote_dir_wsl": "/x", "wsl_exe": "w", "python": "p"},
    {"ssh_host": "h", "remote_dir_windows": "C:/x", "remote_dir_wsl": "/x", "wsl_exe": "w", "python": "p", "stray": 1},
])
def test_bad_config_is_backend_unavailable(tmp_path, monkeypatch, cfg):
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("REK_GPU_CONFIG", str(path))
    with pytest.raises(remote_gpu.BackendUnavailable):
        remote_gpu.load_config()


def test_invalid_job_id_rejected(tmp_path, monkeypatch):
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps({"ssh_host": "h", "remote_dir_windows": "C:/x", "remote_dir_wsl": "/x", "wsl_exe": "w", "python": "p"}))
    monkeypatch.setenv("REK_GPU_CONFIG", str(path))
    with pytest.raises(ContractError):
        remote_gpu.validate_on_gpu("../evil", {"a": b""}, {"c": np.zeros((1, 1), np.float32)})


def test_committed_sources_hold_no_host_details():
    for mod in (remote_gpu, gpu_runner):
        text = open(mod.__file__, encoding="utf-8").read()
        for token in ("ssh pc", "100.", "/home/", "/Users/", "C:\\", "C:/cluster", "owner"):
            assert token not in text


def test_runner_usage_exit_code():
    assert gpu_runner.main(["gpu_runner.py"]) == 2


@pytest.mark.parametrize("family", TRITON_FAMILIES)
def test_runner_bench_reference_matches_fixture(family):
    eps = 1.3e-5 if family in NORM else None
    x = make_class("normal", 3, 37, 11)
    a = gpu_runner.reference64(family, eps, x)
    b = reference(family, eps, x)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("family", ("silu", "gelu_exact", "gelu_tanh"))
def test_elementwise_emits_flat_tiled_grid(family):
    src = render_triton(ir_for(family)).decode("utf-8")
    assert "offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)" in src
    assert "n_elements" in src and "stride_row" not in src and "tl.int64" not in src
    assert "[(triton.cdiv(n, 512),)]" in src and "num_warps=8" in src
    assert f"rek_{family}_kernel[" in src
    assert 'torch.full((rows, width), float("nan")' in src
    config = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CONFIG":
            config = ast.literal_eval(node.value)
    assert config["grid"] == "flat_tiles" and config["output_prefill"] == "nan"


@pytest.mark.parametrize("family", ("rms", "l2", "layer", "rms_out", "softmax"))
def test_row_reduction_keeps_one_program_per_row(family):
    src = render_triton(ir_for(family)).decode("utf-8")
    assert "[(rows,)]" in src and "stride_row" in src and "cdiv" not in src

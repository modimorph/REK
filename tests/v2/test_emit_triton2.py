"""Triton emitter v2 tests: deterministic, syntactically valid sources with masked reductions on CPU; device execution only when CUDA and Triton are present."""
import numpy as np
import pytest

from rek.contracts import compare
from rek.v2 import ir as IR
from rek.v2 import search as S
from rek.v2.dev_oracle import contract_of, reference
from rek.v2.emit_triton import render_triton
from rek.v2.solve import design

CASES = {
    "dev-fused-add-rms-wb": (S.Candidate(("mul", ("add", ("in", "x"), ("in", "r")), ("rsqrt", ("add", ("mean", ("square", ("add", ("in", "x"), ("in", "r")))), S.EPS))), ("w", "b"), eps=3.7e-6), ("add", ("in", "x"), ("in", "r"))),
    "dev-fused-add-rms-w": (S.Candidate(("mul", ("add", ("in", "x"), ("in", "r")), ("rsqrt", ("add", ("mean", ("square", ("add", ("in", "x"), ("in", "r")))), S.EPS))), ("w",), eps=1e-5), ("add", ("in", "x"), ("in", "r"))),
    "dev-softmax": (S.Candidate(("div", ("exp", ("sub", ("in", "x"), ("max", ("in", "x")))), ("sum", ("exp", ("sub", ("in", "x"), ("max", ("in", "x")))))), ("id",)), None),
    "dev-layernorm-wb": (S.Candidate(("mul", ("sub", ("in", "x"), ("mean", ("in", "x"))), ("rsqrt", ("add", ("mean", ("square", ("sub", ("in", "x"), ("mean", ("in", "x"))))), S.EPS))), ("w", "b"), eps=1e-5), None),
    "dev-silu-w": (S.Candidate(("mul", ("in", "x"), ("sigmoid", ("in", "x"))), ("w",)), None),
    "dev-gelu-residual": (S.Candidate(S._gelu_erf(("add", ("in", "x"), ("in", "r"))), ("id",)), ("add", ("in", "x"), ("in", "r"))),
    "dev-maxabs-norm": (S.Candidate(("div", ("in", "x"), ("add", ("max", ("abs", ("in", "x"))), S.EPS)), ("id",), eps=1e-3), None),
    "dev-tanh-affine": (S.Candidate(("tanh", ("mul", ("in", "x"), ("in", "w"))), ("b",)), None),
}


def source(tid):
    cand, res = CASES[tid]
    g, roots = S.to_graph(cand, res)
    names, _ = contract_of(tid)
    return render_triton(g, roots, tuple(names))


@pytest.mark.parametrize("tid", sorted(CASES))
def test_source_is_deterministic_and_compiles(tid):
    a, b = source(tid), source(tid)
    assert a == b
    compile(a, f"{tid}.py", "exec")
    text = a.decode()
    assert "@triton.jit" in text and "mask=mask" in text and 'float("nan")' in text
    for bad in ("import os", "open(", "eval(", "exec(", "subprocess", "numpy"):
        assert bad not in text
    if "tl.sum(" in text:
        assert "tl.where(mask" in text


def test_ir_reference_matches_dev_reference_for_triton_cases():
    for tid, (cand, res) in CASES.items():
        g, roots = S.to_graph(cand, res)
        names, _ = contract_of(tid)
        d = design(77, 5, 33, tuple(names))
        d = {k: d[k] for k in names}
        got = IR.evaluate(g, roots, d)
        want = reference(tid, d)
        for k in want:
            assert compare(want[k], got[k].astype(np.float32), "cpu")["pass"], (tid, k)


def test_centering_is_compensated():
    text = source("dev-layernorm-wb").decode()
    assert text.count("tl.sum(") == 3
    assert "_r = tl.where(mask," in text and "_r, axis=0) / n_cols" in text


def edge_designs(names, seed):
    rng = np.random.default_rng(seed)
    out = []
    for rows, width in [(3, 7), (64, 4093), (2, 4093), (5, 509)]:
        d = design(seed + width, rows, width, tuple(names))
        d["x"] = (3.0 + 1e-5 * rng.normal(0.0, 1.0, (rows, width))).astype(np.float32)
        d["x"][0] = np.float32(3.0)
        if "r" in d:
            d["r"][:] = 0.0
        out.append({k: d[k] for k in names})
    return out


def _cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch


@pytest.mark.parametrize("tid", sorted(CASES))
def test_device_matches_reference(tid, tmp_path):
    torch = _cuda()
    import importlib.util
    p = tmp_path / f"k_{tid.replace('-', '_')}.py"
    p.write_bytes(source(tid))
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names, _ = contract_of(tid)
    cases = []
    for seed, (rows, width) in enumerate([(1, 1), (9, 7), (4, 129), (2, 4096)]):
        d = design(300 + seed, rows, width, tuple(names))
        cases.append({k: d[k] for k in names})
    cases += edge_designs(names, 400)
    for d in cases:
        rows, width = d["x"].shape
        out = mod.run(**{k: torch.from_numpy(v).cuda() for k, v in d.items()})
        torch.cuda.synchronize()
        want = reference(tid, d)
        for k in want:
            assert compare(want[k], out[k].cpu().numpy(), "gpu")["pass"], (tid, rows, width, k)

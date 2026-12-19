"""Deterministic NumPy CPU emitter for IR v2: renders a standalone module with run(**inputs) -> {name: float32 ndarray} from fixed templates and validated literals."""
from __future__ import annotations

import math

from rek.v2 import ir as IR

EMITTER_VERSION = "rek.cpu/2"

_ERF_MATH = '''_ERF = np.frompyfunc(math.erf, 1, 1)


def _erf(v):
    return np.asarray(_ERF(np.asarray(v, dtype=np.float64)), dtype=np.float64)
'''

_ERF_NATIVE = '''try:
    from scipy.special import erf as _SCIPY_ERF
except Exception:
    _SCIPY_ERF = None
ERF_BACKEND = "scipy.special.erf" if _SCIPY_ERF is not None else "math.erf"
_ERF = np.frompyfunc(math.erf, 1, 1)


def _erf(v):
    v = np.asarray(v, dtype=np.float64)
    if _SCIPY_ERF is not None:
        return np.asarray(_SCIPY_ERF(v), dtype=np.float64)
    return np.asarray(_ERF(v), dtype=np.float64)
'''

_HEAD = '''"""REK generated CPU module ({emitter}); expression {digest}; float64 evaluation with one final float32 cast."""
import math

import numpy as np

INPUTS = {inputs}
OUTPUTS = {outputs}
{erf_block}

def _sigmoid(v):
    z = np.exp(-np.abs(v))
    return np.where(v >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))


def _check(kw):
    if set(kw) != set(INPUTS):
        raise ValueError("inputs must be exactly " + ",".join(INPUTS))
    x = np.asarray(kw["x"])
    if not np.issubdtype(x.dtype, np.floating) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must be a non-empty float matrix")
    for name in INPUTS:
        a = np.asarray(kw[name])
        want = x.shape if name in ("x", "r") else (x.shape[1],)
        if not np.issubdtype(a.dtype, np.floating) or a.shape != want:
            raise ValueError("bad shape or dtype for " + name)
    return x.shape


def run(**kw):
    rows, width = _check(kw)
    with np.errstate(all="ignore"):
'''

_UNARY = {
    "neg": "-{a}",
    "sqrt": "np.sqrt({a})",
    "rsqrt": "1.0 / np.sqrt({a})",
    "exp": "np.exp({a})",
    "tanh": "np.tanh({a})",
    "erf": "_erf({a})",
    "sigmoid": "_sigmoid({a})",
    "abs": "np.abs({a})",
    "square": "{a} * {a}",
}
_BINARY = {"add": "{a} + {b}", "sub": "{a} - {b}", "mul": "{a} * {b}", "div": "{a} / {b}"}


def _literal(v: float) -> str:
    if not math.isfinite(v):
        raise IR.IRError("nonfinite literal")
    return "np.float64(" + repr(float(v)) + ")"


def render_cpu(g: IR.Graph, roots: dict[str, int], inputs: tuple[str, ...]) -> bytes:
    IR.validate(g, roots, inputs)
    doc = IR.to_json(g, roots, inputs)
    lines = []
    names: dict[int, str] = {}
    for i, rec in enumerate(doc["nodes"]):
        v = f"v{i}"
        op = rec["op"]
        if op == "input":
            expr = f'np.asarray(kw["{rec["name"]}"], dtype=np.float64)'
        elif op == "const":
            expr = _literal(rec["value"])
        elif op in _UNARY:
            expr = _UNARY[op].format(a=names[rec["args"][0]])
        elif op in _BINARY:
            expr = _BINARY[op].format(a=names[rec["args"][0]], b=names[rec["args"][1]])
        elif op in IR.REDUCE:
            a = names[rec["args"][0]]
            full = f"np.broadcast_to({a}, (rows, width))"
            if op == "sum":
                expr = f"np.sum({full}, axis=1, keepdims=True)"
            elif op == "mean":
                expr = f"np.sum({full}, axis=1, keepdims=True) / float(width)"
            else:
                expr = f"np.max({full}, axis=1, keepdims=True)"
        else:
            raise IR.IRError("unsupported op")
        names[i] = v
        lines.append(f"        {v} = {expr}")
    outs = ", ".join(f'"{k}": np.broadcast_to(v{doc["outputs"][k]}, (rows, width)).astype(np.float32)' for k in IR.OUTPUT_NAMES if k in doc["outputs"])
    lines.append(f"    return {{{outs}}}")
    head = _HEAD.format(emitter=EMITTER_VERSION, digest=IR.ir_digest(doc)[:16], erf_block=(_ERF_NATIVE if any(r["op"] == "erf" for r in doc["nodes"]) else _ERF_MATH), inputs=repr(tuple(inputs)), outputs=repr(tuple(k for k in IR.OUTPUT_NAMES if k in roots)))
    return (head + "\n".join(lines) + "\n").encode()

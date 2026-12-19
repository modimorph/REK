"""Render a validated REK IR into a deterministic standalone NumPy module with a guarded run(x) entry point, float64 compute and one final float32 cast."""
from __future__ import annotations

from rek.contracts import MAX_ROWS, MAX_WIDTH, NORM_FAMILIES, sha256_hex, validate_ir

_ERFC_MATH = "_ERFC = np.frompyfunc(math.erfc, 1, 1)\n"

_ERFC_NATIVE = '''try:
    from scipy.special import erfc as _SCIPY_ERFC
except Exception:
    _SCIPY_ERFC = None
ERF_BACKEND = "scipy.special.erfc" if _SCIPY_ERFC is not None else "math.erfc"
_ERFC = np.frompyfunc(math.erfc, 1, 1)


def _erfc(z):
    if _SCIPY_ERFC is not None:
        return np.asarray(_SCIPY_ERFC(z), dtype=np.float64)
    return _ERFC(z).astype(np.float64)
'''

_HEADER = '''"""REK v1 emitted CPU kernel, family {family}{eps_note}. Dependencies: numpy and the Python standard library{extra_dep}."""
import math

import numpy as np

FAMILY = {family!r}
EPSILON = {eps_literal}
MAX_ROWS = {max_rows}
MAX_WIDTH = {max_width}
SQRT1_2 = 1.0 / math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
{erf_block}

def _guard(x):
    if not isinstance(x, np.ndarray):
        raise TypeError("input must be a numpy.ndarray")
    if x.dtype != np.dtype("<f4"):
        raise ValueError("input dtype must be little-endian float32")
    if x.ndim != 2:
        raise ValueError("input rank must be 2")
    if not x.flags["C_CONTIGUOUS"]:
        raise ValueError("input layout must be C-contiguous; refusing to copy")
    rows, width = x.shape
    if not (1 <= rows <= MAX_ROWS and 1 <= width <= MAX_WIDTH):
        raise ValueError("input shape outside the supported contract")


def run(x):
    _guard(x)
    x64 = x.astype(np.float64)
    width = x64.shape[1]
{body}
    return np.ascontiguousarray(out.astype(np.float32))
'''

_BODIES = {
    "rms": (
        "    mean_sq = np.sum(x64 * x64, axis=1, dtype=np.float64, keepdims=True) / width\n"
        "    out = x64 / np.sqrt(mean_sq + EPSILON)"
    ),
    "layer": (
        "    mean = np.sum(x64, axis=1, dtype=np.float64, keepdims=True) / width\n"
        "    centered = x64 - mean\n"
        "    var = np.sum(centered * centered, axis=1, dtype=np.float64, keepdims=True) / width\n"
        "    out = centered / np.sqrt(var + EPSILON)"
    ),
    "l2": (
        "    sum_sq = np.sum(x64 * x64, axis=1, dtype=np.float64, keepdims=True)\n"
        "    out = x64 / np.sqrt(sum_sq + EPSILON)"
    ),
    "rms_out": (
        "    mean_sq = np.sum(x64 * x64, axis=1, dtype=np.float64, keepdims=True) / width\n"
        "    out = x64 / (np.sqrt(mean_sq) + EPSILON)"
    ),
    "softmax": (
        "    shifted = x64 - np.max(x64, axis=1, keepdims=True)\n"
        "    ex = np.exp(shifted)\n"
        "    out = ex / np.sum(ex, axis=1, dtype=np.float64, keepdims=True)"
    ),
    "silu": (
        "    ex = np.exp(-np.abs(x64))\n"
        "    out = np.where(x64 >= 0.0, x64 / (1.0 + ex), x64 * ex / (1.0 + ex))"
    ),
    "gelu_exact": (
        "    erfc = _erfc(-x64 * SQRT1_2)\n"
        "    with np.errstate(invalid=\"ignore\"):\n"
        "        out = np.where(np.isinf(x64), np.where(x64 > 0.0, x64, -0.0), 0.5 * x64 * erfc)"
    ),
    "gelu_tanh": (
        "    inner = SQRT_2_OVER_PI * (x64 + 0.044715 * x64 * x64 * x64)\n"
        "    ex = np.exp(-np.abs(2.0 * inner))\n"
        "    sig = np.where(inner >= 0.0, 1.0 / (1.0 + ex), ex / (1.0 + ex))\n"
        "    with np.errstate(invalid=\"ignore\"):\n"
        "        out = np.where(np.isinf(x64), np.where(x64 > 0.0, x64, -0.0), x64 * sig)"
    ),
}


def render_cpu(ir: dict) -> bytes:
    ir = validate_ir(ir)
    fam = ir["family"]
    if fam in NORM_FAMILIES:
        eps = ir["parameters"]["epsilon"]
        eps_literal, eps_note = repr(float(eps)), f", epsilon {float(eps)!r}"
    else:
        eps_literal, eps_note = "None", ""
    src = _HEADER.format(family=fam, eps_note=eps_note, eps_literal=eps_literal, max_rows=MAX_ROWS,
                         max_width=MAX_WIDTH, body=_BODIES[fam],
                         erf_block=_ERFC_NATIVE if fam == "gelu_exact" else _ERFC_MATH,
                         extra_dep=", with scipy.special used when importable" if fam == "gelu_exact" else " only")
    return src.encode("utf-8")


def source_digest(ir: dict) -> str:
    return sha256_hex(render_cpu(ir))

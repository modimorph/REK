"""Deterministic Triton source emitter: renders a standalone one-program-per-row kernel module from a validated REK IR using fixed reviewed templates and validated literals only."""
from __future__ import annotations

import math
import re

from rek.contracts import FAMILIES, MAX_ROWS, MAX_WIDTH, NORM_FAMILIES, ContractError, ir_digest, validate_ir

EMITTER_VERSION = "rek.triton/1"
TRITON_FAMILIES = ("rms", "l2", "layer", "rms_out", "softmax", "silu", "gelu_exact", "gelu_tanh")
WARPS_RULE = ((2048, 8), (512, 4), (1, 2))
ELEMENTWISE_FAMILIES = ("silu", "gelu_exact", "gelu_tanh")
FLAT_BLOCK = 512
FLAT_WARPS = 8

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_FLOAT_RE = re.compile(r"^[0-9]+(\.[0-9]+)?(e[+-]?[0-9]+)?$")
_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_HEADER = '''"""REK generated Triton kernel module ({emitter}); family {family}; one program per row with float32 accumulation."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KERNEL_NAME = "{kernel}"
MAX_WIDTH = {max_width}
MAX_ROWS = {max_rows}
CONFIG = {config}


class UnsupportedInput(ValueError):
    pass


'''

_LOAD_ZERO = '''    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
'''

_LOAD_NEG_INF = '''    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
    x = tl.load(x_ptr + base + cols, mask=mask, other=-float("inf"))
'''

_LOAD_FLAT = '''    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
'''

_STORE_FLAT = '''    tl.store(y_ptr + offs, y, mask=mask)


'''

_STORE = '''    tl.store(y_ptr + base + cols, y, mask=mask)


'''

_BODIES = {
    "rms": (_LOAD_ZERO, '''    mean_sq = tl.sum(x * x, axis=0) / n_cols
    denom = tl.sqrt_rn(mean_sq + {eps})
    y = x / denom
'''),
    "l2": (_LOAD_ZERO, '''    sum_sq = tl.sum(x * x, axis=0)
    denom = tl.sqrt_rn(sum_sq + {eps})
    y = x / denom
'''),
    "rms_out": (_LOAD_ZERO, '''    mean_sq = tl.sum(x * x, axis=0) / n_cols
    denom = tl.sqrt_rn(mean_sq) + {eps}
    y = x / denom
'''),
    "layer": (_LOAD_ZERO, '''    mean_first = tl.sum(x, axis=0) / n_cols
    resid_first = tl.where(mask, x - mean_first, 0.0)
    correction = tl.sum(resid_first, axis=0) / n_cols
    centered = tl.where(mask, resid_first - correction, 0.0)
    var = tl.sum(centered * centered, axis=0) / n_cols
    denom = tl.sqrt_rn(var + {eps})
    y = centered / denom
'''),
    "softmax": (_LOAD_NEG_INF, '''    row_max = tl.max(x, axis=0)
    shifted = tl.exp(x - row_max)
    shifted = tl.where(mask, shifted, 0.0)
    total = tl.sum(shifted, axis=0)
    y = shifted / total
'''),
    "silu": (_LOAD_FLAT, '''    z = tl.exp(-tl.abs(x))
    sig = tl.where(x >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
    y = x * sig
'''),
    "gelu_exact": (_LOAD_FLAT, '''    y = 0.5 * x * libdevice.erfc(-x * 0.7071067811865476)
    y = tl.where(x == float("-inf"), -tl.zeros_like(y), y)
'''),
    "gelu_tanh": (_LOAD_FLAT, '''    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    z = tl.exp(-tl.abs(2.0 * inner))
    sig = tl.where(inner >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
    y = x * sig
    y = tl.where(x == float("-inf"), -tl.zeros_like(y), y)
'''),
}

_SIGNATURE = '''@triton.jit
def {kernel}(x_ptr, y_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
'''

_SIGNATURE_FLAT = '''@triton.jit
def {kernel}(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
'''

_WRAPPER_FLAT = '''def run(x):
    if not isinstance(x, torch.Tensor):
        raise UnsupportedInput("input must be a torch tensor")
    if x.device.type != "cuda":
        raise UnsupportedInput("input must be on a CUDA device")
    if x.dtype != torch.float32:
        raise UnsupportedInput("input must be float32")
    if x.dim() != 2:
        raise UnsupportedInput("input must be 2-D")
    if not x.is_contiguous():
        raise UnsupportedInput("input must be C-contiguous")
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows < 1 or rows > MAX_ROWS or width < 1 or width > MAX_WIDTH:
        raise UnsupportedInput("shape outside the supported envelope")
    n = rows * width
    y = torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device)
    {kernel}[(triton.cdiv(n, {block}),)](x, y, n, BLOCK={block}, num_warps={warps})
    return y
'''

_WRAPPER = '''def _num_warps(block):
    for threshold, warps in {warps_rule}:
        if block >= threshold:
            return warps
    return 2


def run(x):
    if not isinstance(x, torch.Tensor):
        raise UnsupportedInput("input must be a torch tensor")
    if x.device.type != "cuda":
        raise UnsupportedInput("input must be on a CUDA device")
    if x.dtype != torch.float32:
        raise UnsupportedInput("input must be float32")
    if x.dim() != 2:
        raise UnsupportedInput("input must be 2-D")
    if not x.is_contiguous():
        raise UnsupportedInput("input must be C-contiguous")
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows < 1 or rows > MAX_ROWS or width < 1 or width > MAX_WIDTH:
        raise UnsupportedInput("shape outside the supported envelope")
    block = triton.next_power_of_2(width)
    y = torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device)
    {kernel}[(rows,)](x, y, width, x.stride(0), BLOCK=block, num_warps=_num_warps(block))
    return y
'''


def kernel_name(family: str) -> str:
    name = f"rek_{family}_kernel"
    if not _NAME_RE.match(name):
        raise ContractError("invalid kernel name")
    return name


def epsilon_literal(eps: object) -> str:
    if type(eps) is not float or not math.isfinite(eps) or eps <= 0.0:
        raise ContractError("epsilon must be a positive finite float")
    lit = repr(eps)
    if not _FLOAT_RE.match(lit) or float(lit) != eps:
        raise ContractError("epsilon literal does not round-trip")
    return lit


def _config_literal(family: str, eps_lit: str | None, digest: str) -> str:
    if family not in FAMILIES or not _HEX_RE.match(digest):
        raise ContractError("invalid config value")
    if family in ELEMENTWISE_FAMILIES:
        eps_flat = eps_lit if eps_lit is not None else "None"
        return (
            "{"
            f'"emitter": "{EMITTER_VERSION}", '
            f'"family": "{family}", '
            f'"epsilon": {eps_flat}, '
            f'"ir_digest": "{digest}", '
            f'"max_width": {MAX_WIDTH}, '
            f'"block_rule": "fixed {FLAT_BLOCK}", '
            f'"warps_rule": "fixed {FLAT_WARPS}", '
            '"accumulator": "float32", '
            '"grid": "flat_tiles", '
            '"output_prefill": "nan"'
            "}"
        )
    warps = "(" + ", ".join(f"({t}, {w})" for t, w in WARPS_RULE) + ")"
    eps_part = eps_lit if eps_lit is not None else "None"
    return (
        "{"
        f'"emitter": "{EMITTER_VERSION}", '
        f'"family": "{family}", '
        f'"epsilon": {eps_part}, '
        f'"ir_digest": "{digest}", '
        f'"max_width": {MAX_WIDTH}, '
        '"block_rule": "next_power_of_2(width)", '
        f'"warps_rule": {warps}, '
        '"accumulator": "float32", '
        '"grid": "one_program_per_row", '
        '"output_prefill": "nan"'
        "}"
    )


def render_triton(ir: dict) -> bytes:
    ir = validate_ir(ir)
    family = ir["family"]
    if family not in TRITON_FAMILIES:
        raise ContractError(f"family {family!r} has no Triton template")
    eps_lit = epsilon_literal(ir["parameters"]["epsilon"]) if family in NORM_FAMILIES else None
    kernel = kernel_name(family)
    digest = ir_digest(ir)
    load, body = _BODIES[family]
    warps = "(" + ", ".join(f"({t}, {w})" for t, w in WARPS_RULE) + ")"
    if family in ELEMENTWISE_FAMILIES:
        return "".join([
            _HEADER.format(
                emitter=EMITTER_VERSION,
                family=family,
                kernel=kernel,
                max_width=MAX_WIDTH,
                max_rows=MAX_ROWS,
                config=_config_literal(family, eps_lit, digest),
            ).replace("one program per row", "flat tiles"),
            _SIGNATURE_FLAT.format(kernel=kernel),
            load,
            body,
            _STORE_FLAT,
            _WRAPPER_FLAT.format(kernel=kernel, block=FLAT_BLOCK, warps=FLAT_WARPS),
        ]).encode("utf-8")
    parts = [
        _HEADER.format(
            emitter=EMITTER_VERSION,
            family=family,
            kernel=kernel,
            max_width=MAX_WIDTH,
            max_rows=MAX_ROWS,
            config=_config_literal(family, eps_lit, digest),
        ),
        _SIGNATURE.format(kernel=kernel),
        load,
        body.format(eps=eps_lit) if eps_lit is not None else body,
        _STORE,
        _WRAPPER.format(kernel=kernel, warps_rule=warps),
    ]
    return "".join(parts).encode("utf-8")

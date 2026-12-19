"""Deterministic Triton emitter for row-wise IR v2: one program per row, masked float32 reductions, explicit epsilon placement, NaN-prefilled outputs, from fixed templates and validated literals."""
from __future__ import annotations

import math

from rek.v2 import ir as IR

EMITTER_VERSION = "rek.triton/2"
MAX_WIDTH = 4096
MAX_ROWS = 64
WARPS_RULE = ((2048, 8), (512, 4), (1, 2))

_HEAD = '''"""REK generated Triton module ({emitter}); expression {digest}; one program per row with float32 accumulation."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KERNEL_NAME = "{kernel}"
INPUTS = {inputs}
OUTPUTS = {outputs}
MAX_WIDTH = {max_width}
MAX_ROWS = {max_rows}
CONFIG = {{"emitter": "{emitter}", "digest": "{digest_full}", "warps_rule": {warps_rule}}}


class UnsupportedInput(ValueError):
    pass


@triton.jit
def {kernel}({params}, n_cols, stride_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
'''

_TAIL = '''

def _num_warps(block):
    for threshold, warps in CONFIG["warps_rule"]:
        if block >= threshold:
            return warps
    return 2


def _check(name, t, shape):
    if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or t.dtype != torch.float32:
        raise UnsupportedInput(name + " must be a float32 CUDA tensor")
    if tuple(t.shape) != tuple(shape) or not t.is_contiguous():
        raise UnsupportedInput(name + " has an unsupported shape or layout")


def run(**kw):
    if set(kw) != set(INPUTS):
        raise UnsupportedInput("inputs must be exactly " + ",".join(INPUTS))
    x = kw["x"]
    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise UnsupportedInput("x must be a 2-D tensor")
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows < 1 or rows > MAX_ROWS or width < 1 or width > MAX_WIDTH:
        raise UnsupportedInput("shape outside the supported envelope")
    for name in INPUTS:
        _check(name, kw[name], (rows, width) if name in ("x", "r") else (width,))
    block = triton.next_power_of_2(width)
    outs = {{name: torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device) for name in OUTPUTS}}
    args = [kw[name] for name in INPUTS] + [outs[name] for name in OUTPUTS]
    {kernel}[(rows,)](*args, width, x.stride(0), BLOCK=block, num_warps=_num_warps(block))
    return outs
'''

_UNARY = {
    "neg": "-{a}",
    "sqrt": "tl.sqrt_rn({a})",
    "rsqrt": "1.0 / tl.sqrt_rn({a})",
    "exp": "tl.exp({a})",
    "tanh": "libdevice.tanh({a})",
    "erf": "libdevice.erf({a})",
    "abs": "tl.abs({a})",
    "square": "{a} * {a}",
}
_BINARY = {"add": "{a} + {b}", "sub": "{a} - {b}", "mul": "{a} * {b}", "div": "{a} / {b}"}


def _literal(v: float) -> str:
    if not math.isfinite(v):
        raise IR.IRError("nonfinite literal")
    return repr(float(v))


def _is_centering(doc: dict, rec: dict) -> bool:
    a, m = rec["args"]
    node = doc["nodes"][m]
    return node["op"] == "mean" and node["args"][0] == a


def render_triton(g: IR.Graph, roots: dict[str, int], inputs: tuple[str, ...]) -> bytes:
    IR.validate(g, roots, inputs)
    doc = IR.to_json(g, roots, inputs)
    digest = IR.ir_digest(doc)
    kernel = "rek2_" + digest[:12]
    outputs = tuple(k for k in IR.OUTPUT_NAMES if k in roots)
    params = ", ".join([f"{n}_ptr" for n in inputs] + [f"{n}_out_ptr" for n in outputs])
    body: list[str] = []
    for i, rec in enumerate(doc["nodes"]):
        v = f"v{i}"
        op = rec["op"]
        if op == "input":
            n = rec["name"]
            off = "base + cols" if n in ("x", "r") else "cols"
            body.append(f"    {v} = tl.load({n}_ptr + {off}, mask=mask, other=0.0)")
        elif op == "const":
            body.append(f"    {v} = {_literal(rec['value'])}")
        elif op == "sigmoid":
            a = f"v{rec['args'][0]}"
            body.append(f"    {v}_z = tl.exp(-tl.abs({a}))")
            body.append(f"    {v} = tl.where({a} >= 0.0, 1.0 / (1.0 + {v}_z), {v}_z / (1.0 + {v}_z))")
        elif op in _UNARY:
            body.append(f"    {v} = " + _UNARY[op].format(a=f"v{rec['args'][0]}"))
        elif op == "sub" and _is_centering(doc, rec):
            a = f"v{rec['args'][0]}"
            m = f"v{rec['args'][1]}"
            body.append(f"    {v}_r = tl.where(mask, {a} - {m}, 0.0)")
            body.append(f"    {v} = {v}_r - tl.sum({v}_r, axis=0) / n_cols")
        elif op in _BINARY:
            body.append(f"    {v} = " + _BINARY[op].format(a=f"v{rec['args'][0]}", b=f"v{rec['args'][1]}"))
        elif op in ("sum", "mean"):
            a = f"v{rec['args'][0]}"
            body.append(f"    {v} = tl.sum(tl.where(mask, {a}, 0.0), axis=0)" + (" / n_cols" if op == "mean" else ""))
        elif op == "max":
            a = f"v{rec['args'][0]}"
            body.append(f"    {v} = tl.max(tl.where(mask, {a}, -float(\"inf\")), axis=0)")
        else:
            raise IR.IRError("unsupported op for Triton")
    for name in outputs:
        k = doc["outputs"][name]
        body.append(f"    tl.store({name}_out_ptr + base + cols, v{k} + tl.zeros([BLOCK], dtype=tl.float32), mask=mask)")
    head = _HEAD.format(emitter=EMITTER_VERSION, digest=digest[:16], digest_full=digest, kernel=kernel, inputs=repr(tuple(inputs)), outputs=repr(outputs), max_width=MAX_WIDTH, max_rows=MAX_ROWS, warps_rule=repr(WARPS_RULE), params=params)
    return (head + "\n".join(body) + "\n" + _TAIL.format(kernel=kernel)).encode()

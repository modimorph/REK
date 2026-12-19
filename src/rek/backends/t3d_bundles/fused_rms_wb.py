"""REK generated Triton module (rek.triton/2); expression 24f60e6d03f79441; one program per row with float32 accumulation."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KERNEL_NAME = "rek2_24f60e6d03f7"
INPUTS = ('x', 'r', 'w', 'b')
OUTPUTS = ('out', 'residual')
MAX_WIDTH = 4096
MAX_ROWS = 64
CONFIG = {"emitter": "rek.triton/2", "digest": "24f60e6d03f7944133a1816e7e7e9769b8d6890ae408ecedf8a267fc36bc18b1", "warps_rule": ((2048, 8), (512, 4), (1, 2))}


class UnsupportedInput(ValueError):
    pass


@triton.jit
def rek2_24f60e6d03f7(x_ptr, r_ptr, w_ptr, b_ptr, out_out_ptr, residual_out_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
    v0 = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    v1 = tl.load(r_ptr + base + cols, mask=mask, other=0.0)
    v2 = tl.load(w_ptr + cols, mask=mask, other=0.0)
    v3 = v1 + v0
    v4 = v3 * v3
    v5 = tl.sum(tl.where(mask, v4, 0.0), axis=0) / n_cols
    v6 = 3.7e-06
    v7 = v6 + v5
    v8 = 1.0 / tl.sqrt_rn(v7)
    v9 = v3 * v8
    v10 = v9 * v2
    v11 = tl.load(b_ptr + cols, mask=mask, other=0.0)
    v12 = v11 + v10
    tl.store(out_out_ptr + base + cols, v12 + tl.zeros([BLOCK], dtype=tl.float32), mask=mask)
    tl.store(residual_out_ptr + base + cols, v3 + tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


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
    outs = {name: torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device) for name in OUTPUTS}
    args = [kw[name] for name in INPUTS] + [outs[name] for name in OUTPUTS]
    rek2_24f60e6d03f7[(rows,)](*args, width, x.stride(0), BLOCK=block, num_warps=_num_warps(block))
    return outs

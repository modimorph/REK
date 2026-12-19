"""REK generated Triton kernel module (rek.triton/1); family gelu_tanh; one program per row with float32 accumulation."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KERNEL_NAME = "rek_gelu_tanh_kernel"
MAX_WIDTH = 4096
MAX_ROWS = 64
CONFIG = {"emitter": "rek.triton/1", "family": "gelu_tanh", "epsilon": None, "ir_digest": "845ce96056e7ea745a155e18133645d1ca30c218f23b4867d1777cf3fc9a99bd", "max_width": 4096, "block_rule": "next_power_of_2(width)", "warps_rule": ((2048, 8), (512, 4), (1, 2)), "accumulator": "float32", "grid": "one_program_per_row", "output_prefill": "nan"}


class UnsupportedInput(ValueError):
    pass


@triton.jit
def rek_gelu_tanh_kernel(x_ptr, y_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = 0.5 * x * (1.0 + libdevice.tanh(inner))
    tl.store(y_ptr + base + cols, y, mask=mask)


def _num_warps(block):
    for threshold, warps in ((2048, 8), (512, 4), (1, 2)):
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
    block = 512
    y = torch.full((rows, width), float("nan"), dtype=torch.float32, device=x.device)
    rek_gelu_tanh_kernel[(rows, triton.cdiv(width, block))](x, y, width, x.stride(0), BLOCK=block, num_warps=8)
    return y

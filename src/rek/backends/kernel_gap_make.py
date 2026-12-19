"""Builds the T3c single-change variants of the emitted gelu_tanh Triton module from the emitter output, by exact text replacement in a copy."""
from __future__ import annotations

import sys
from pathlib import Path

from rek.backends import kernel_gap_driver as kd
from rek.backends import timing_v2_driver as d

LOAD_OLD = '''    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
'''
LOAD_TILED = '''    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row.to(tl.int64) * stride_row
'''
LAUNCH_OLD = "{k}[(rows,)](x, y, width, x.stride(0), BLOCK=block, num_warps=_num_warps(block))"
BLOCK_OLD = "    block = triton.next_power_of_2(width)\n"


def tiled(source: str, tile: int, warps: int) -> str:
    out = source.replace(LOAD_OLD, LOAD_TILED)
    out = out.replace(BLOCK_OLD, f"    block = {tile}\n")
    out = out.replace(LAUNCH_OLD.format(k="rek_gelu_tanh_kernel"), f"rek_gelu_tanh_kernel[(rows, triton.cdiv(width, block))](x, y, width, x.stride(0), BLOCK=block, num_warps={warps})")
    assert out != source and "program_id(1)" in out and f"num_warps={warps})" in out
    return out


def int32_index(source: str) -> str:
    out = source.replace("base = row.to(tl.int64) * stride_row", "base = row * stride_row")
    assert out != source
    return out


def build(name: str) -> str:
    source = d.candidate_source()[0].decode()
    if name.startswith("tile"):
        _, tile, warps = name.split("_")
        return tiled(source, int(tile), int(warps))
    if name.startswith("t") and name.endswith("_i32"):
        _, tile, warps, _ = name.split("_")
        return int32_index(tiled(source, int(tile), int(warps)))
    raise SystemExit(f"unknown variant {name}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        (kd.VARIANT_DIR / f"{n}.py").write_text(build(n))
        print("wrote", n)

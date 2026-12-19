"""Emits a standalone Triton module with run(q, k, v) for one identified AttnSpec: one program per (query head, query row), online softmax over key blocks."""

from __future__ import annotations

EMPTY_CODES = {"nan": 0, "zero": 1, "uniform": 2}

TEMPLATE = '''"""REK T8 generated Triton attention kernel; one program per query head and row, float32 online softmax."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

HEADS_Q = {heads_q}
HEADS_KV = {heads_kv}
HEAD_DIM = {head_dim}
HEAD_MAP = {head_map!r}


class UnsupportedInput(ValueError):
    pass


@triton.jit
def rek_attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, map_ptr, lq, lk, d,
                    sqh, sqi, skh, skj, svh, svj, soh, soi,
                    SCALE: tl.constexpr, SOFTCAP: tl.constexpr, HAS_CAP: tl.constexpr,
                    CAUSAL: tl.constexpr, BOTTOM_RIGHT: tl.constexpr, WINDOW: tl.constexpr,
                    HAS_WINDOW: tl.constexpr, EMPTY: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    h = tl.program_id(0)
    i = tl.program_id(1)
    g = tl.load(map_ptr + h)
    offs_d = tl.arange(0, BLOCK_D)
    dmask = offs_d < d
    q = tl.load(q_ptr + h * sqh + i * sqi + offs_d, mask=dmask, other=0.0)
    last = i + (lk - lq) * BOTTOM_RIGHT
    m = tl.max(tl.full([BLOCK_N], -float("inf"), tl.float32), axis=0)
    l = tl.sum(tl.zeros([BLOCK_N], tl.float32), axis=0)
    acc = tl.zeros([BLOCK_D], tl.float32)
    vsum = tl.zeros([BLOCK_D], tl.float32)
    for start in range(0, lk, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        nmask = offs_n < lk
        keep = nmask
        if CAUSAL:
            keep = keep & (offs_n <= last)
        if HAS_WINDOW:
            keep = keep & (offs_n >= last - WINDOW + 1)
        tile_mask = nmask[:, None] & dmask[None, :]
        kblk = tl.load(k_ptr + g * skh + offs_n[:, None] * skj + offs_d[None, :], mask=tile_mask, other=0.0)
        vblk = tl.load(v_ptr + g * svh + offs_n[:, None] * svj + offs_d[None, :], mask=tile_mask, other=0.0)
        s = tl.sum(kblk * q[None, :], axis=1) * SCALE
        if HAS_CAP:
            s = SOFTCAP * libdevice.tanh(s / SOFTCAP)
        s = tl.where(keep, s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.where(keep, tl.exp(s - m_safe), 0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vblk, axis=0)
        l = l * alpha + tl.sum(p, axis=0)
        m = m_new
        vsum += tl.sum(vblk, axis=0)
    safe_l = tl.where(l > 0, l, 1.0)
    out = acc / safe_l
    if EMPTY == 0:
        fill = tl.full([BLOCK_D], float("nan"), tl.float32)
    elif EMPTY == 1:
        fill = tl.zeros([BLOCK_D], tl.float32)
    else:
        fill = vsum / lk
    out = tl.where(l > 0, out, fill)
    tl.store(o_ptr + h * soh + i * soi + offs_d, out, mask=dmask)


def run(q, k, v):
    for t in (q, k, v):
        if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or t.dtype != torch.float32 or t.dim() != 3:
            raise UnsupportedInput("inputs must be 3-D float32 CUDA tensors")
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if q.shape[0] != HEADS_Q or k.shape[0] != HEADS_KV or v.shape[0] != HEADS_KV or q.shape[2] != HEAD_DIM:
        raise UnsupportedInput("shape does not match the identified spec")
    lq, lk, d = int(q.shape[1]), int(k.shape[1]), int(q.shape[2])
    out = torch.empty((HEADS_Q, lq, d), dtype=torch.float32, device=q.device)
    head_map = torch.tensor(HEAD_MAP, dtype=torch.int32, device=q.device)
    rek_attn_kernel[(HEADS_Q, lq)](
        q, k, v, out, head_map, lq, lk, d,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), out.stride(0), out.stride(1),
        SCALE={scale!r}, SOFTCAP={softcap!r}, HAS_CAP={has_cap}, CAUSAL={causal}, BOTTOM_RIGHT={bottom_right},
        WINDOW={window}, HAS_WINDOW={has_window}, EMPTY={empty}, BLOCK_N=64,
        BLOCK_D=triton.next_power_of_2(d))
    return out
'''


def emit_triton_source(spec) -> str:
    return TEMPLATE.format(
        heads_q=spec.heads_q,
        heads_kv=spec.heads_kv,
        head_dim=spec.head_dim,
        head_map=tuple(int(g) for g in spec.head_map),
        scale=float(spec.scale),
        softcap=float(spec.softcap or 1.0),
        has_cap=spec.softcap is not None,
        causal=spec.causal != "none",
        bottom_right=1 if spec.causal == "bottom_right" else 0,
        window=int(spec.window or 1),
        has_window=spec.window is not None,
        empty=EMPTY_CODES[spec.empty_rows],
    )

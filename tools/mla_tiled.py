"""Narrow query-blocked Triton CUDA kernel experiment for prefill Gated MLA.

Targets prefill Q == S with fixed head/latent/shared/value geometry:
  H = 8, L = 64, shared = 8, V = 16
using query-blocked tiled FP32 tl.dot(..., input_precision="ieee") (no TF32),
causal online softmax over K tiles including tail masks, shared-key K-dim padded
8 -> 16 for tl.dot, latent value aggregation, Wuv projection, and per-channel
sigmoid gating into pre-allocated out_gated (no final wo output projection).

Importable without a GPU; CUDA/Triton are imported lazily inside make_launcher.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rek import mla_device as md
from rek.contracts import ContractError

KERNEL_NAME = "rek_gated_mla_tiled_prefill_kernel"
FIXED_HEADS = 8
FIXED_LATENT = 64
FIXED_SHARED = 8
FIXED_SHARED_PAD = 16
FIXED_VALUE = 16
MAX_TOKENS = 4096

VALID_BLOCKS = (16, 32)
VALID_WARPS = (1, 2, 4)

_TILED_KERNEL: Any = None
tl: Any = None


def _get_tiled_kernel(triton: Any, tl_mod: Any) -> Any:
    global _TILED_KERNEL, tl
    if _TILED_KERNEL is not None:
        return _TILED_KERNEL
    tl = tl_mod

    @triton.jit
    def rek_gated_mla_tiled_prefill_kernel(
        q_lat_ptr,
        qs_ptr,
        c_ptr,
        ks_ptr,
        wuv_ptr,
        gate_ptr,
        out_ptr,
        sq_h,
        sq_q,
        sqs_h,
        sqs_q,
        sc_s,
        sks_s,
        sw_h,
        sw_l,
        sg_q,
        sg_h,
        so_q,
        so_h,
        n_tokens,
        scale,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        q_block = tl.program_id(0)
        h = tl.program_id(1)
        h64 = h.to(tl.int64)

        q_start = q_block * BLOCK_Q
        offs_q = q_start + tl.arange(0, BLOCK_Q)
        q64 = offs_q.to(tl.int64)
        mask_q = offs_q < n_tokens

        offs_l = tl.arange(0, 64)
        l64 = offs_l.to(tl.int64)
        offs_s = tl.arange(0, 16)
        mask_s = offs_s < 8
        offs_v = tl.arange(0, 16)

        # Load query block once and reuse across all K tiles
        q_lat_tile = tl.load(
            q_lat_ptr + h64 * sq_h + q64[:, None] * sq_q + offs_l[None, :],
            mask=mask_q[:, None],
            other=0.0,
        )  # (BLOCK_Q, 64)
        qs_tile = tl.load(
            qs_ptr + h64 * sqs_h + q64[:, None] * sqs_q + offs_s[None, :],
            mask=mask_q[:, None] & mask_s[None, :],
            other=0.0,
        )  # (BLOCK_Q, 16), cols 8..15 zero-padded for tl.dot

        m_i = tl.zeros([BLOCK_Q], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, 64], dtype=tl.float32)

        # Strictly skip key tiles beyond the last valid query in this query block
        k_end = tl.minimum(n_tokens, q_start + BLOCK_Q)
        for k_start in range(0, k_end, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k64 = offs_k.to(tl.int64)
            mask_k = offs_k < n_tokens

            c_tile = tl.load(
                c_ptr + k64[:, None] * sc_s + offs_l[None, :],
                mask=mask_k[:, None],
                other=0.0,
            )  # (BLOCK_K, 64)
            ks_tile = tl.load(
                ks_ptr + k64[:, None] * sks_s + offs_s[None, :],
                mask=mask_k[:, None] & mask_s[None, :],
                other=0.0,
            )  # (BLOCK_K, 16), cols 8..15 zero-padded for tl.dot

            s_lat = tl.dot(q_lat_tile, tl.trans(c_tile), input_precision="ieee")
            s_shared = tl.dot(qs_tile, tl.trans(ks_tile), input_precision="ieee")
            scores = (s_lat + s_shared) * scale

            valid_qk = (offs_k[None, :] <= offs_q[:, None]) & mask_k[None, :]
            scores = tl.where(valid_qk, scores, float("-inf"))

            tile_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m_i, tile_max)
            alpha = tl.exp(m_i - new_m)
            p = tl.where(valid_qk, tl.exp(scores - new_m[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p, c_tile, acc=acc, input_precision="ieee")
            m_i = new_m

        o_lat = acc / l_i[:, None]  # (BLOCK_Q, 64)

        wuv_tile = tl.load(
            wuv_ptr + h64 * sw_h + l64[:, None] * sw_l + offs_v[None, :],
        )  # (64, 16)
        o_val = tl.dot(o_lat, wuv_tile, input_precision="ieee")  # (BLOCK_Q, 16)

        g_in = tl.load(
            gate_ptr + q64[:, None] * sg_q + h64 * sg_h + offs_v[None, :],
            mask=mask_q[:, None],
            other=0.0,
        )  # (BLOCK_Q, 16)
        z = tl.exp(-tl.abs(g_in))
        sig = tl.where(g_in >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
        gated = o_val * sig

        tl.store(
            out_ptr + q64[:, None] * so_q + h64 * so_h + offs_v[None, :],
            gated,
            mask=mask_q[:, None],
        )

    _TILED_KERNEL = rek_gated_mla_tiled_prefill_kernel
    return _TILED_KERNEL


def _validate_tile_and_warp_config(scale: Any, block_q: Any, block_k: Any, num_warps: Any) -> float:
    if type(block_q) is not int or block_q not in VALID_BLOCKS:
        raise ContractError(f"block_q must be one of {VALID_BLOCKS}, got {block_q!r}")
    if type(block_k) is not int or block_k not in VALID_BLOCKS:
        raise ContractError(f"block_k must be one of {VALID_BLOCKS}, got {block_k!r}")
    if type(num_warps) is not int or num_warps not in VALID_WARPS:
        raise ContractError(f"num_warps must be one of {VALID_WARPS}, got {num_warps!r}")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0.0:
        raise ContractError(f"scale must be a finite positive float, got {scale!r}")
    return float(scale)


def _validate_cuda_operands(torch: Any, gt: Any, out_gated: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(gt, dict):
        raise ContractError("gt must be a dict of preprojected CUDA tensors")
    required = ("q_lat", "qs", "c", "ks", "wuv", "gate_logits")
    missing = [k for k in required if k not in gt]
    if missing:
        raise ContractError(f"gt missing required keys: {missing}")

    q_lat = gt["q_lat"]
    if not isinstance(q_lat, torch.Tensor):
        raise ContractError("q_lat must be a torch.Tensor")
    if q_lat.ndim != 3:
        raise ContractError(f"q_lat must be 3D (H, Q, L), got shape {tuple(q_lat.shape)}")
    q_len = int(q_lat.shape[1])
    if q_len < 1 or q_len > MAX_TOKENS:
        raise ContractError(f"prefill sequence length Q must be in [1, {MAX_TOKENS}], got {q_len}")

    expected: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
        "q_lat": ((FIXED_HEADS, q_len, FIXED_LATENT), (q_len * FIXED_LATENT, FIXED_LATENT, 1)),
        "qs": ((FIXED_HEADS, q_len, FIXED_SHARED), (q_len * FIXED_SHARED, FIXED_SHARED, 1)),
        "c": ((q_len, FIXED_LATENT), (FIXED_LATENT, 1)),
        "ks": ((q_len, FIXED_SHARED), (FIXED_SHARED, 1)),
        "wuv": ((FIXED_HEADS, FIXED_LATENT, FIXED_VALUE), (FIXED_LATENT * FIXED_VALUE, FIXED_VALUE, 1)),
        "gate_logits": ((q_len, FIXED_HEADS, FIXED_VALUE), (FIXED_HEADS * FIXED_VALUE, FIXED_VALUE, 1)),
        "out_gated": ((q_len, FIXED_HEADS, FIXED_VALUE), (FIXED_HEADS * FIXED_VALUE, FIXED_VALUE, 1)),
    }

    all_tensors = {k: gt[k] for k in required}
    all_tensors["out_gated"] = out_gated

    dev = None
    for name, arr in all_tensors.items():
        want_shape, want_stride = expected[name]
        if not isinstance(arr, torch.Tensor):
            raise ContractError(f"{name} must be a torch.Tensor")
        if arr.device.type != "cuda":
            raise ContractError(f"{name} must be placed on CUDA, got {arr.device}")
        if dev is None:
            dev = arr.device
        elif arr.device != dev:
            raise ContractError(f"{name} device mismatch: {arr.device} != {dev}")
        if arr.dtype != torch.float32:
            raise ContractError(f"{name} must be float32, got {arr.dtype}")
        if tuple(arr.shape) != want_shape:
            raise ContractError(f"{name} shape mismatch: expected {want_shape}, got {tuple(arr.shape)}")
        if not arr.is_contiguous() or tuple(arr.stride()) != want_stride:
            raise ContractError(
                f"{name} must be C-contiguous with stride {want_stride}, got {tuple(arr.stride())}"
            )

    out_ptr = out_gated.data_ptr()
    for name in required:
        if gt[name].data_ptr() == out_ptr:
            raise ContractError(f"out_gated must not alias input tensor {name!r}")

    return q_len, all_tensors


def make_launcher(
    gt: dict[str, Any],
    out_gated: Any,
    scale: float,
    block_q: int = 16,
    block_k: int = 32,
    num_warps: int = 1,
) -> Callable[[], None]:
    """Validate fixed-geometry prefill CUDA tensors and return a zero-argument Triton launch callable."""
    scale_f = _validate_tile_and_warp_config(scale, block_q, block_k, num_warps)
    ok, reason, torch, triton, tl_mod = md._probe_cuda_stack()
    if not ok:
        raise RuntimeError(f"CUDA/Triton unavailable: {reason}")

    q_len, tensors = _validate_cuda_operands(torch, gt, out_gated)
    kernel = _get_tiled_kernel(triton, tl_mod)

    q_lat = tensors["q_lat"]
    qs = tensors["qs"]
    c = tensors["c"]
    ks = tensors["ks"]
    wuv = tensors["wuv"]
    gate_logits = tensors["gate_logits"]
    out = tensors["out_gated"]

    grid = (triton.cdiv(q_len, block_q), FIXED_HEADS)
    sq_h, sq_q = int(q_lat.stride(0)), int(q_lat.stride(1))
    sqs_h, sqs_q = int(qs.stride(0)), int(qs.stride(1))
    sc_s = int(c.stride(0))
    sks_s = int(ks.stride(0))
    sw_h, sw_l = int(wuv.stride(0)), int(wuv.stride(1))
    sg_q, sg_h = int(gate_logits.stride(0)), int(gate_logits.stride(1))
    so_q, so_h = int(out.stride(0)), int(out.stride(1))

    def launch() -> None:
        kernel[grid](
            q_lat,
            qs,
            c,
            ks,
            wuv,
            gate_logits,
            out,
            sq_h,
            sq_q,
            sqs_h,
            sqs_q,
            sc_s,
            sks_s,
            sw_h,
            sw_l,
            sg_q,
            sg_h,
            so_q,
            so_h,
            q_len,
            scale_f,
            BLOCK_Q=block_q,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )

    return launch

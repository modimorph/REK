"""Synthetic public Kimi K3 width check (pre-output-projection ONLY, no rotation, no perf claims).
Geometry: tokens=17, heads=96, latent=512, content=128, shared=64, value=128, scale=1/sqrt(192).
Compares against explicit FP64 expanded K/V via rek.contracts.compare(..., path=device) (strict CPU
tolerances on CPU, GPU tolerances on GPU) plus a shared-key removal negative control.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rek import mla_device as md
from rek.contracts import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT,
    EXIT_OK,
    EXIT_VERIFY_FAILED,
    ContractError,
    compare,
    framed_digest,
    record_digest,
)

SCHEMA = "rek.mla_public_width/1"
TOKENS, HEADS, LATENT, CONTENT, SHARED, VALUE = 17, 96, 512, 128, 64, 128
SCALE = 1.0 / math.sqrt(float(CONTENT + SHARED))
MODES = ("prefill", "decode")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(np.clip(-z, -80.0, 80.0))), dtype=z.dtype)


def make_operands(seed: int) -> dict[str, np.ndarray]:
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a non-negative int")
    rng = np.random.Generator(np.random.PCG64(seed))
    inv_l = 1.0 / math.sqrt(float(LATENT))
    return {
        "q": np.ascontiguousarray(rng.standard_normal((TOKENS, HEADS, CONTENT)), dtype=np.float32),
        "qs": np.ascontiguousarray(rng.standard_normal((TOKENS, HEADS, SHARED)), dtype=np.float32),
        "c": np.ascontiguousarray(rng.standard_normal((TOKENS, LATENT)), dtype=np.float32),
        "ks": np.ascontiguousarray(rng.standard_normal((TOKENS, SHARED)), dtype=np.float32),
        "wuk": np.ascontiguousarray(rng.standard_normal((HEADS, LATENT, CONTENT)) * inv_l, dtype=np.float32),
        "wuv": np.ascontiguousarray(rng.standard_normal((HEADS, LATENT, VALUE)) * inv_l, dtype=np.float32),
        "gate_logits": np.ascontiguousarray(rng.standard_normal((TOKENS, HEADS, VALUE)), dtype=np.float32),
    }


def explicit_fp64_expanded_ref(ops: dict[str, np.ndarray], mode: str) -> np.ndarray:
    q_slice, row_offset = (slice(None), 0) if mode == "prefill" else (slice(TOKENS - 1, TOKENS), TOKENS - 1)
    q64, qs64 = ops["q"][q_slice].astype(np.float64), ops["qs"][q_slice].astype(np.float64)
    c64, ks64 = ops["c"].astype(np.float64), ops["ks"].astype(np.float64)
    wuk64, wuv64 = ops["wuk"].astype(np.float64), ops["wuv"].astype(np.float64)
    g64 = _sigmoid(ops["gate_logits"][q_slice].astype(np.float64))
    q_len = q64.shape[0]
    mask = np.arange(TOKENS)[None, :] > (np.arange(q_len)[:, None] + row_offset)
    out = np.empty((q_len, HEADS, VALUE), dtype=np.float64)
    for h in range(HEADS):
        k, v = c64 @ wuk64[h], c64 @ wuv64[h]
        s = np.where(mask, -np.inf, (q64[:, h] @ k.T + qs64[:, h] @ ks64.T) * SCALE)
        e = np.exp(s - np.max(s, axis=-1, keepdims=True))
        out[:, h, :] = ((e / np.sum(e, axis=-1, keepdims=True)) @ v) * g64[:, h, :]
    return out.reshape(q_len, HEADS * VALUE)


def preproject_absorbed_fp32(ops: dict[str, np.ndarray], mode: str) -> tuple[dict[str, np.ndarray], int]:
    q_slice, row_offset = (slice(None), 0) if mode == "prefill" else (slice(TOKENS - 1, TOKENS), TOKENS - 1)
    return {
        "q_lat": np.ascontiguousarray(np.einsum("qhc,hlc->hql", ops["q"][q_slice], ops["wuk"]), dtype=np.float32),
        "qs": np.ascontiguousarray(ops["qs"][q_slice].transpose(1, 0, 2), dtype=np.float32),
        "c": ops["c"], "ks": ops["ks"], "wuv": ops["wuv"],
        "gate_logits": np.ascontiguousarray(ops["gate_logits"][q_slice], dtype=np.float32),
    }, row_offset


def cpu_absorbed_fp32(pre: dict[str, np.ndarray], row_offset: int, *, use_shared: bool = True) -> np.ndarray:
    q_lat, qs, c, ks, wuv, gl = pre["q_lat"], pre["qs"], pre["c"], pre["ks"], pre["wuv"], pre["gate_logits"]
    q_len = q_lat.shape[1]
    s = (np.matmul(q_lat, c.T) + (np.matmul(qs, ks.T) if use_shared else 0.0)) * np.float32(SCALE)
    s = np.where(np.arange(TOKENS)[None, :] > (np.arange(q_len)[:, None] + row_offset), np.float32(-np.inf), s)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    o = np.matmul(np.matmul(e / np.sum(e, axis=-1, keepdims=True), c), wuv).transpose(1, 0, 2)
    return np.ascontiguousarray((o * _sigmoid(gl)).reshape(q_len, HEADS * VALUE), dtype=np.float32)


def launch_fixed_width_triton(torch: Any, triton: Any, tl_mod: Any, gt: dict[str, Any], row_offset: int, num_warps: int = 16) -> Any:
    """Separately guarded fixed-shape launcher ONLY for this experiment (never changes mla_device limits)."""
    if type(num_warps) is not int or num_warps not in (8, 16, 32):
        raise ContractError("num_warps must be 8, 16, or 32")
    q_len = TOKENS if row_offset == 0 else (1 if row_offset == TOKENS - 1 else -1)
    if q_len < 1:
        raise ContractError(f"row_offset must be 0 or {TOKENS - 1}, got {row_offset}")
    want = {
        "q_lat": (HEADS, q_len, LATENT), "qs": (HEADS, q_len, SHARED), "c": (TOKENS, LATENT),
        "ks": (TOKENS, SHARED), "wuv": (HEADS, LATENT, VALUE), "gate_logits": (q_len, HEADS, VALUE),
    }
    dev = None
    for k, shape in want.items():
        arr = gt.get(k)
        if not isinstance(arr, torch.Tensor) or arr.device.type != "cuda" or arr.dtype != torch.float32:
            raise ContractError(f"{k} must be a CUDA float32 torch.Tensor")
        dev = arr.device if dev is None else dev
        if arr.device != dev or tuple(arr.shape) != shape or not arr.is_contiguous() or not bool(torch.isfinite(arr).all().item()):
            raise ContractError(f"{k} failed fixed-shape/device/contiguity/finiteness guard: expected {shape}")
    out = torch.full((q_len, HEADS, VALUE), float("nan"), dtype=torch.float32, device=dev)
    q_lat, qs, c, ks, wuv, gl = gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"]
    md._get_triton_kernel(triton, tl_mod)[(q_len, HEADS)](
        q_lat, qs, c, ks, wuv, gl, out, q_lat.stride(0), q_lat.stride(1), qs.stride(0), qs.stride(1),
        c.stride(0), ks.stride(0), wuv.stride(0), wuv.stride(1), gl.stride(0), gl.stride(1), out.stride(0), out.stride(1),
        TOKENS, LATENT, SHARED, VALUE, row_offset, float(SCALE),
        BLOCK_K=16, BLOCK_L=LATENT, BLOCK_S=SHARED, BLOCK_V=VALUE, num_warps=num_warps,
    )
    return out.reshape(q_len, HEADS * VALUE)


def run_verification(seed: int = 7, device: str = "cpu", num_warps: int = 16) -> dict[str, Any]:
    if device not in ("cpu", "gpu") or type(num_warps) is not int or num_warps not in (8, 16, 32):
        raise ContractError(f"invalid device={device!r} or num_warps={num_warps!r} (want 8, 16, or 32)")
    ops = make_operands(seed)
    op_digest = framed_digest("rek.mla_public_width.ops", [k.encode() + ops[k].tobytes("C") for k in sorted(ops)])
    base = {
        "schema": SCHEMA, "device_requested": device, "seed": seed, "operands_digest": op_digest,
        "geometry": {"tokens": TOKENS, "heads": HEADS, "latent": LATENT, "content": CONTENT, "shared": SHARED, "value": VALUE, "scale": SCALE},
        "scope": "Pre-output-projection synthetic Kimi K3 width verification only; no rotation, no timing or performance claims.",
        "performance_claimed": False,
    }
    torch = triton = tl_mod = dev = None
    if device == "gpu":
        ok, reason, torch, triton, tl_mod = md._probe_cuda_stack()
        if not ok:
            rep = {**base, "status": "blocked", "reason": reason, "gpu_executed": False, "cases": []}
            rep["digest"] = record_digest("rek.mla_public_width", rep, exclude="digest")
            return rep
        dev = torch.device("cuda:0")

    cases = []
    for mode in MODES:
        ref = explicit_fp64_expanded_ref(ops, mode)
        pre, row_offset = preproject_absorbed_fp32(ops, mode)
        if device == "cpu":
            pos, neg = cpu_absorbed_fp32(pre, row_offset, use_shared=True), cpu_absorbed_fp32(pre, row_offset, use_shared=False)
        else:
            gt = {k: torch.from_numpy(v).to(dev).contiguous() for k, v in pre.items()}
            pos_t = launch_fixed_width_triton(torch, triton, tl_mod, gt, row_offset, num_warps=num_warps)
            neg_t = launch_fixed_width_triton(torch, triton, tl_mod, {**gt, "ks": torch.zeros_like(gt["ks"])}, row_offset, num_warps=num_warps)
            torch.cuda.synchronize()
            pos, neg = pos_t.detach().cpu().numpy(), neg_t.detach().cpu().numpy()
        c_pos, c_neg = compare(ref, pos, path=device), compare(ref, neg, path=device)
        cases.append({
            "mode": mode, "row_offset": row_offset, "query_tokens": int(ref.shape[0]),
            "positive_compare": c_pos, "negative_shared_key_removed_compare": c_neg, "ok": bool(c_pos["pass"] and not c_neg["pass"]),
        })
    all_ok = all(c["ok"] for c in cases)
    rep = {
        **base, "status": "ok" if all_ok else "failed_verification", "gpu_executed": device == "gpu",
        "num_warps": num_warps if device == "gpu" else None,
        "device_name": torch.cuda.get_device_name(0) if device == "gpu" else "cpu_numpy",
        "cases": cases, "all_ok": all_ok,
    }
    rep["digest"] = record_digest("rek.mla_public_width", rep, exclude="digest")
    return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python tools/mla_public_width.py", description="Public Kimi K3 width MLA check.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--num-warps", type=int, default=16)
    try:
        a = p.parse_args(argv)
        rep = run_verification(seed=a.seed, device=a.device, num_warps=a.num_warps)
    except ContractError as exc:
        sys.stdout.write(json.dumps({"schema": SCHEMA, "status": "error", "error": str(exc)}, sort_keys=True) + "\n")
        return EXIT_CONTRACT
    sys.stdout.write(json.dumps(rep, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return EXIT_BACKEND_UNAVAILABLE if rep["status"] == "blocked" else (EXIT_OK if rep["status"] == "ok" else EXIT_VERIFY_FAILED)

if __name__ == "__main__":
    raise SystemExit(main())

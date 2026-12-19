"""Standalone bounded GPU-capable Gated MLA path: Triton JIT fused causal latent attention
with shared NoPE key slice, per-channel sigmoid gate, FP32 semantics, GPU output projection,
matched PyTorch CUDA comparator, CUDA-event warm timing, bandwidth calibration, and safe
honest blocked JSON verdict when CUDA/torch/triton are unavailable.

CLI: python -m rek.mla_device
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from typing import Any

import numpy as np

from rek import mla_probe as mp
from rek.contracts import (
    EXIT_BACKEND_UNAVAILABLE, EXIT_CONTRACT, EXIT_OK, EXIT_VERIFY_FAILED,
    ContractError, compare, framed_digest, record_digest,
)

SCHEMA = "rek.mla_device/1"
KERNEL_NAME = "rek_gated_mla_fused_kernel"
MODES = ("prefill", "decode")
MAX_KEYS, MAX_LATENT, MAX_SHARED, MAX_VALUE = 4096, 128, 64, 64
DEFAULT_SHAPES = (
    ("mla_probe_default", mp.Dims()),
    ("mla_synthetic_64", mp.Dims(tokens=64, model=64, heads=8, latent=64, content=16, shared=8, value=16)),
)
_TRITON_KERNEL: Any = None


def _probe_cuda_stack() -> tuple[bool, str | None, Any, Any, Any]:
    """Lazily import torch/triton and verify a live CUDA device without failing on CPU hosts."""
    try:
        import torch
    except Exception as exc:
        return False, f"torch_unavailable: {type(exc).__name__}: {exc}", None, None, None
    try:
        import triton
        import triton.language as tl
    except Exception as exc:
        return False, f"triton_unavailable: {type(exc).__name__}: {exc}", torch, None, None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return False, "cuda_device_unavailable: torch.cuda.is_available() is False", torch, triton, tl
    except Exception as exc:
        return False, f"cuda_probe_failed: {type(exc).__name__}: {exc}", torch, triton, tl
    return True, None, torch, triton, tl


def _validate_dims(dims: mp.Dims) -> None:
    if not isinstance(dims, mp.Dims):
        raise ContractError("dims must be rek.mla_probe.Dims")
    vals = (dims.tokens, dims.model, dims.heads, dims.latent, dims.content, dims.shared, dims.value)
    if any(type(v) is not int or v < 1 for v in vals):
        raise ContractError("all Dims fields must be positive ints")
    if dims.tokens > MAX_KEYS or dims.latent > MAX_LATENT or dims.shared > MAX_SHARED or dims.value > MAX_VALUE:
        raise ContractError("dims exceed bounded GPU kernel envelope")


def make_preprojected_fixture(dims: mp.Dims, seed: int, mode: str = "prefill") -> dict[str, Any]:
    """Build deterministic preprojected FP32 inputs and independent float64 CPU reference from mla_probe."""
    _validate_dims(dims)
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a non-negative int")
    if mode not in MODES:
        raise ContractError(f"mode must be one of {MODES}, got {mode!r}")

    weights = mp.make_weights(dims, "channel", seed)
    x = mp.make_inputs(dims, seed + 1)
    ref_full = mp.explicit_reference(x, weights, "channel", dims)
    row_offset = 0 if mode == "prefill" else dims.tokens - 1
    q_slice = slice(None) if mode == "prefill" else slice(dims.tokens - 1, dims.tokens)

    w32, x32 = mp.cast(weights, np.float32), np.ascontiguousarray(x, dtype=np.float32)
    q, qs, c, ks = mp.projections(x32, w32)
    q_sub = q[q_slice]
    tensors = {
        "q_lat": np.ascontiguousarray(np.einsum("qhc,hlc->hql", q_sub, w32["wuk"]), dtype=np.float32),
        "qs": np.ascontiguousarray(qs[q_slice].transpose(1, 0, 2), dtype=np.float32),
        "c": np.ascontiguousarray(c, dtype=np.float32),
        "ks": np.ascontiguousarray(ks, dtype=np.float32),
        "wuv": np.ascontiguousarray(w32["wuv"], dtype=np.float32),
        "gate_logits": np.ascontiguousarray((x32[q_slice] @ w32["wg"]).reshape(q_sub.shape[0], dims.heads, dims.value), dtype=np.float32),
        "wo": np.ascontiguousarray(w32["wo"], dtype=np.float32),
    }
    digest = framed_digest("rek.mla_device.fixture", [k.encode() + tensors[k].tobytes("C") for k in sorted(tensors)])
    return {
        "dims": dims, "mode": mode, "seed": seed, "row_offset": row_offset,
        "scale": float(1.0 / math.sqrt(dims.content + dims.shared)), "tensors": tensors,
        "ref_gated": ref_full["gated"][q_slice], "ref_out": ref_full["out"][q_slice], "fixture_digest": digest,
    }


def cpu_preprojected_eval(
    fixture: dict[str, Any], *, use_shared: bool = True, apply_gate: bool = True, causal_shift: int = 0
) -> np.ndarray:
    """CPU float32 evaluator on preprojected inputs (supports numerical negative controls)."""
    t = fixture["tensors"]
    q_lat, qs, c, ks, wuv, gate_logits, wo = t["q_lat"], t["qs"], t["c"], t["ks"], t["wuv"], t["gate_logits"], t["wo"]
    heads, q_len, _ = q_lat.shape
    n_keys = c.shape[0]
    scores = np.matmul(q_lat, c.T) + (np.matmul(qs, ks.T) if use_shared else 0.0)
    scores = scores * np.float32(fixture["scale"])
    mask = np.arange(n_keys)[None, :] > (np.arange(q_len)[:, None] + int(fixture["row_offset"]) + int(causal_shift))
    scores = np.where(mask, np.float32(-np.inf), scores)
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    o = np.matmul(np.matmul(probs, c), wuv).transpose(1, 0, 2)
    gated = (o * mp.sigmoid(gate_logits)) if apply_gate else o
    return np.ascontiguousarray(gated.reshape(q_len, heads * wuv.shape[2]) @ wo, dtype=np.float32)


def _check_cuda_inputs(
    torch: Any, q_lat: Any, qs: Any, c: Any, ks: Any, wuv: Any, gate_logits: Any, wo: Any, row_offset: int
) -> tuple[int, int, int, int, int, int]:
    dev = None
    for name, arr, ndim in (
        ("q_lat", q_lat, 3), ("qs", qs, 3), ("c", c, 2), ("ks", ks, 2),
        ("wuv", wuv, 3), ("gate_logits", gate_logits, 3), ("wo", wo, 2),
    ):
        if not isinstance(arr, torch.Tensor):
            raise ContractError(f"{name} must be a torch.Tensor")
        if arr.device.type != "cuda":
            raise ContractError(f"{name} must be placed on CUDA, got {arr.device}")
        dev = arr.device if dev is None else dev
        if arr.device != dev:
            raise ContractError(f"{name} device mismatch: {arr.device} != {dev}")
        if arr.dtype != torch.float32 or arr.ndim != ndim or not arr.is_contiguous():
            raise ContractError(f"{name} must be {ndim}D C-contiguous float32")
    h, q_len, n_lat = (int(v) for v in q_lat.shape)
    n_keys, n_shared, n_val = int(c.shape[0]), int(ks.shape[1]), int(wuv.shape[2])
    if (
        qs.shape != (h, q_len, n_shared) or c.shape != (n_keys, n_lat) or ks.shape != (n_keys, n_shared)
        or wuv.shape != (h, n_lat, n_val) or gate_logits.shape != (q_len, h, n_val) or wo.shape[0] != h * n_val
    ):
        raise ContractError("preprojected tensor shape mismatch")
    if not (1 <= n_keys <= MAX_KEYS and 1 <= n_lat <= MAX_LATENT and 1 <= n_shared <= MAX_SHARED and 1 <= n_val <= MAX_VALUE):
        raise ContractError("tensor dimensions outside bounded GPU kernel envelope")
    if type(row_offset) is not int or row_offset < 0 or row_offset + q_len > n_keys:
        raise ContractError(f"invalid row_offset={row_offset} for q_len={q_len}, n_keys={n_keys}")
    return h, q_len, n_keys, n_lat, n_shared, n_val


def _get_triton_kernel(triton: Any, tl_mod: Any) -> Any:
    global _TRITON_KERNEL, tl
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL
    tl = tl_mod

    @triton.jit
    def rek_gated_mla_fused_kernel(
        q_lat_ptr, qs_ptr, c_ptr, ks_ptr, wuv_ptr, gate_ptr, out_ptr,
        sq_h, sq_q, sqs_h, sqs_q, sc_s, sks_s, sw_h, sw_l, sg_q, sg_h, so_q, so_h,
        n_keys, n_lat, n_shared, n_val, row_offset, scale,
        BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        q, h = tl.program_id(0), tl.program_id(1)
        q64, h64 = q.to(tl.int64), h.to(tl.int64)
        k_end = tl.minimum(n_keys, row_offset + q + 1)
        offs_l = tl.arange(0, BLOCK_L)
        mask_l = offs_l < n_lat
        l64 = offs_l.to(tl.int64)
        offs_s = tl.arange(0, BLOCK_S)
        mask_s = offs_s < n_shared

        q_l = tl.load(q_lat_ptr + h64 * sq_h + q64 * sq_q + offs_l, mask=mask_l, other=0.0)
        q_s = tl.load(qs_ptr + h64 * sqs_h + q64 * sqs_q + offs_s, mask=mask_s, other=0.0)
        zero_s = tl.sum(tl.zeros([BLOCK_K], dtype=tl.float32), axis=0)
        m_i, l_i = zero_s - float("inf"), zero_s
        acc_lat = tl.zeros([BLOCK_L], dtype=tl.float32)

        for k_start in range(0, k_end, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            valid_k = offs_k < k_end
            k64 = offs_k.to(tl.int64)
            c_tile = tl.load(c_ptr + k64[:, None] * sc_s + offs_l[None, :], mask=valid_k[:, None] & mask_l[None, :], other=0.0)
            ks_tile = tl.load(ks_ptr + k64[:, None] * sks_s + offs_s[None, :], mask=valid_k[:, None] & mask_s[None, :], other=0.0)
            scores = (tl.sum(c_tile * q_l[None, :], axis=1) + tl.sum(ks_tile * q_s[None, :], axis=1)) * scale
            scores = tl.where(valid_k, scores, float("-inf"))
            new_m = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - new_m)
            p = tl.where(valid_k, tl.exp(scores - new_m), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc_lat = acc_lat * alpha + tl.sum(p[:, None] * c_tile, axis=0)
            m_i = new_m

        o_lat = acc_lat / l_i
        offs_v = tl.arange(0, BLOCK_V)
        mask_v = offs_v < n_val
        wuv_tile = tl.load(wuv_ptr + h64 * sw_h + l64[:, None] * sw_l + offs_v[None, :], mask=mask_l[:, None] & mask_v[None, :], other=0.0)
        o_val = tl.sum(o_lat[:, None] * wuv_tile, axis=0)
        g_in = tl.load(gate_ptr + q64 * sg_q + h64 * sg_h + offs_v, mask=mask_v, other=0.0)
        z = tl.exp(-tl.abs(g_in))
        sig = tl.where(g_in >= 0.0, 1.0 / (1.0 + z), z / (1.0 + z))
        tl.store(out_ptr + q64 * so_q + h64 * so_h + offs_v, o_val * sig, mask=mask_v)

    _TRITON_KERNEL = rek_gated_mla_fused_kernel
    return _TRITON_KERNEL


def run_triton_mla_cuda(
    q_lat: Any, qs: Any, c: Any, ks: Any, wuv: Any, gate_logits: Any, wo: Any, row_offset: int, scale: float
) -> Any:
    """Execute fused Triton causal latent attention + sigmoid gate and GPU FP32 output projection."""
    ok, reason, torch, triton, tl_mod = _probe_cuda_stack()
    if not ok:
        raise RuntimeError(f"CUDA/Triton unavailable: {reason}")
    h, q_len, n_keys, n_lat, n_shared, n_val = _check_cuda_inputs(
        torch, q_lat, qs, c, ks, wuv, gate_logits, wo, row_offset
    )
    out_gated = torch.full((q_len, h, n_val), float("nan"), dtype=torch.float32, device=q_lat.device)
    _get_triton_kernel(triton, tl_mod)[(q_len, h)](
        q_lat, qs, c, ks, wuv, gate_logits, out_gated,
        q_lat.stride(0), q_lat.stride(1), qs.stride(0), qs.stride(1),
        c.stride(0), ks.stride(0), wuv.stride(0), wuv.stride(1),
        gate_logits.stride(0), gate_logits.stride(1), out_gated.stride(0), out_gated.stride(1),
        n_keys, n_lat, n_shared, n_val, row_offset, float(scale),
        BLOCK_K=16, BLOCK_L=max(8, triton.next_power_of_2(n_lat)),
        BLOCK_S=max(8, triton.next_power_of_2(n_shared)),
        BLOCK_V=max(8, triton.next_power_of_2(n_val)), num_warps=4,
    )
    out = torch.matmul(out_gated.reshape(q_len, h * n_val), wo)
    if out.device.type != "cuda" or out.dtype != torch.float32:
        raise ContractError("unexpected output placement or dtype")
    return out


def run_torch_mla_cuda(
    q_lat: Any, qs: Any, c: Any, ks: Any, wuv: Any, gate_logits: Any, wo: Any, row_offset: int, scale: float
) -> Any:
    """Matched PyTorch CUDA FP32 comparator on identical preprojected CUDA inputs."""
    ok, reason, torch, _, _ = _probe_cuda_stack()
    if not ok:
        raise RuntimeError(f"CUDA unavailable: {reason}")
    h, q_len, n_keys, _, _, n_val = _check_cuda_inputs(torch, q_lat, qs, c, ks, wuv, gate_logits, wo, row_offset)
    dev = q_lat.device
    scores = (torch.matmul(q_lat, c.T) + torch.matmul(qs, ks.T)) * float(scale)
    mask = torch.arange(n_keys, device=dev)[None, :] > (torch.arange(q_len, device=dev)[:, None] + row_offset)
    probs = torch.softmax(scores.masked_fill(mask.unsqueeze(0), float("-inf")), dim=-1)
    o = torch.matmul(torch.matmul(probs, c), wuv).permute(1, 0, 2)
    return torch.matmul((o * torch.sigmoid(gate_logits)).reshape(q_len, h * n_val), wo)


def _cuda_event_dist(torch: Any, fn: Any, warmup: int, blocks: int, reps: int) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if reps <= 0:
        s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record(); fn(); e0.record(); torch.cuda.synchronize()
        reps = max(1, min(2000, int(math.ceil(1.0 / max(float(s0.elapsed_time(e0)), 1e-4)))))
    us = []
    for _ in range(blocks):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(reps):
            fn()
        en.record(); torch.cuda.synchronize()
        us.append(float(st.elapsed_time(en)) * 1000.0 / reps)
    arr = np.asarray(us, dtype=np.float64)
    return {
        "n_blocks": int(arr.size), "reps": int(reps), "median_us": float(np.median(arr)),
        "p10_us": float(np.percentile(arr, 10.0)), "p90_us": float(np.percentile(arr, 90.0)),
        "min_us": float(np.min(arr)), "max_us": float(np.max(arr)),
        "std_us": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def calibrate_cuda_bandwidth(torch: Any, device: Any, n_bytes: int = 16 * 1024 * 1024, blocks: int = 15) -> dict[str, Any]:
    """Bounded device-to-device float32 copy bandwidth calibration via CUDA events."""
    n_elems = n_bytes // 4
    src = torch.ones(n_elems, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    dist = _cuda_event_dist(torch, lambda: dst.copy_(src), warmup=5, blocks=blocks, reps=4)
    return {
        "copy_bytes_each_way": int(n_elems * 4), "logical_bytes_moved": int(n_elems * 8),
        "measured_gb_s": float((n_elems * 8) / max(dist["median_us"] * 1e-6, 1e-12) / 1e9), "timing": dist,
    }


def run_device_experiment(seed: int = 7, warmup: int = 10, blocks: int = 20, reps: int = 0) -> dict[str, Any]:
    """Run bounded GPU Gated MLA verification + CUDA event timing, or return honest blocked JSON."""
    if any(type(v) is not int for v in (seed, warmup, blocks, reps)) or seed < 0 or warmup < 0 or blocks < 2 or reps < 0:
        raise ContractError("invalid seed, warmup, blocks, or reps")
    ok, reason, torch, triton, _ = _probe_cuda_stack()
    host = {"os": platform.platform(terse=True), "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__}
    if not ok:
        rep: dict[str, Any] = {
            "schema": SCHEMA, "status": "blocked", "reason": reason, "gpu_executed": False, "speed_claimed": False,
            "kernel_name": KERNEL_NAME, "seed": seed, "host": host, "device": None, "bandwidth_calibration": None, "cases": [],
        }
        rep["digest"] = record_digest("rek.mla_device", rep, exclude="digest")
        return rep

    dev = torch.device("cuda:0")
    props, (free_b, total_b) = torch.cuda.get_device_properties(0), torch.cuda.mem_get_info(0)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        bw, cases = calibrate_cuda_bandwidth(torch, dev), []
        for idx, (label, dims) in enumerate(DEFAULT_SHAPES):
            for mode in MODES:
                fx = make_preprojected_fixture(dims, seed + 100 * idx + (0 if mode == "prefill" else 17), mode)
                gt = {k: torch.from_numpy(v).to(dev, non_blocking=False).contiguous() for k, v in fx["tensors"].items()}
                torch.cuda.synchronize()
                args = (gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"])
                out_tri, out_ref = run_triton_mla_cuda(*args), run_torch_mla_cuda(*args)
                torch.cuda.synchronize()
                cmp_tri = compare(fx["ref_out"], out_tri.detach().cpu().numpy(), path="gpu")
                cmp_ref = compare(fx["ref_out"], out_ref.detach().cpu().numpy(), path="gpu")
                case_ok = bool(cmp_tri["pass"] and cmp_ref["pass"])
                if case_ok:
                    tri_t = _cuda_event_dist(torch, lambda: run_triton_mla_cuda(*args), warmup, blocks, reps)
                    ref_t = _cuda_event_dist(torch, lambda: run_torch_mla_cuda(*args), warmup, blocks, reps)
                    ratio, skip_reason, fail_diag = float(ref_t["median_us"] / max(tri_t["median_us"], 1e-12)), None, None
                else:
                    tri_t, ref_t, ratio, skip_reason = None, None, None, "comparison_failed"
                    fail_diag = {
                        "triton_pass": bool(cmp_tri["pass"]),
                        "triton_reason": cmp_tri.get("reason"),
                        "triton_max_norm_error": cmp_tri.get("max_norm_error"),
                        "torch_pass": bool(cmp_ref["pass"]),
                        "torch_reason": cmp_ref.get("reason"),
                        "torch_max_norm_error": cmp_ref.get("max_norm_error"),
                    }
                cases.append({
                    "name": f"{label}_{mode}", "mode": mode, "dims": asdict(dims), "fixture_digest": fx["fixture_digest"],
                    "triton_compare": cmp_tri, "torch_compare": cmp_ref, "triton_timing_us": tri_t, "torch_timing_us": ref_t,
                    "median_ratio_torch_over_triton": ratio, "timing_skipped_reason": skip_reason,
                    "failure_diagnostics": fail_diag, "passed": case_ok,
                })
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    all_passed = all(c["passed"] for c in cases)
    rep = {
        "schema": SCHEMA, "status": "ok" if all_passed else "failed_verification",
        "reason": None if all_passed else "one_or_more_cases_failed_gpu_compare",
        "gpu_executed": True, "speed_claimed": False, "kernel_name": KERNEL_NAME, "seed": seed, "host": host,
        "device": {
            "device_name": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": int(props.total_memory), "free_memory_bytes": int(free_b),
            "reported_total_bytes": int(total_b), "torch": torch.__version__, "triton": triton.__version__,
            "cuda_runtime": torch.version.cuda, "fp32_matmul_tf32_disabled": True,
        },
        "bandwidth_calibration": bw, "cases": cases,
    }
    rep["digest"] = record_digest("rek.mla_device", rep, exclude="digest")
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rek.mla_device", description="Bounded GPU Gated MLA Triton/PyTorch experiment.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--reps", type=int, default=0)
    try:
        args = parser.parse_args(argv)
        report = run_device_experiment(seed=args.seed, warmup=args.warmup, blocks=args.blocks, reps=args.reps)
    except ContractError as exc:
        sys.stdout.write(json.dumps({"schema": SCHEMA, "status": "error", "error": str(exc)}, sort_keys=True, indent=2) + "\n")
        return EXIT_CONTRACT
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return EXIT_BACKEND_UNAVAILABLE if report["status"] == "blocked" else (EXIT_OK if report["status"] == "ok" else EXIT_VERIFY_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())

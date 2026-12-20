"""Standalone optional RTX 4090 roofline & profiling helper for rek_gated_mla_fused_kernel.

Targets ONLY the existing fused FP32 Triton kernel (rek.mla_device._get_triton_kernel) using
the exact same launch arguments as rek.mla_device.run_triton_mla_cuda.

Features:
- Deterministic default 256-key, 8-head prefill fixture from rek.mla_profile (seed & shape controls).
- Validates BOTH intermediate gated kernel output (ref_gated) and final output (ref_out) against
  the explicit float64 CPU reference under unchanged rek.contracts.compare(..., path="gpu") gates.
- CUDA graph replay timing isolating the fused kernel alone (excludes final wo matmul, NaN fill,
  and allocations from capture), reporting medians and variability.
- Simple eager single-launch mode (--profile-mode ncu) for external Nsight Compute filtering.
- Empirical FP32 no-TF32 GEMM and >L2 streaming copy calibration (counting both read and write).
- Documented conservative useful FLOP model for exactly rek_gated_mla_fused_kernel.
- Fail-closed roofline evaluation requiring measured external DRAM read/write byte counters
  (never claims 90% from runtime ratios or logical-byte proxies).

Importable without a GPU; exits 3 with honest structured JSON when CUDA/torch/triton are absent.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rek import mla_device as md
from rek import mla_probe as mp
from rek import mla_profile as mprof
from rek.contracts import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT,
    EXIT_OK,
    EXIT_VERIFY_FAILED,
    ContractError,
    compare,
    record_digest,
)

SCHEMA = "rek.mla_roofline/1"
PROFILE_MODES = ("graph", "ncu", "calibrate")
VALID_NUM_WARPS = (1, 2, 4, 8)
DEFAULT_SHAPE = "mla_synthetic_256"
SHAPE_CATALOG: dict[str, mp.Dims] = dict(mprof.PROFILE_SHAPES)


def resolve_dims(
    shape: str = DEFAULT_SHAPE,
    *,
    tokens: int | None = None,
    model: int | None = None,
    heads: int | None = None,
    latent: int | None = None,
    content: int | None = None,
    shared: int | None = None,
    value: int | None = None,
) -> mp.Dims:
    """Resolve preset shape from mla_profile with optional explicit dimension overrides."""
    if shape not in SHAPE_CATALOG:
        raise ContractError(f"unknown shape {shape!r}; expected one of {sorted(SHAPE_CATALOG)}")
    base = SHAPE_CATALOG[shape]
    dims = mp.Dims(
        tokens=base.tokens if tokens is None else tokens,
        model=base.model if model is None else model,
        heads=base.heads if heads is None else heads,
        latent=base.latent if latent is None else latent,
        content=base.content if content is None else content,
        shared=base.shared if shared is None else shared,
        value=base.value if value is None else value,
    )
    md._validate_dims(dims)
    return dims


def conservative_useful_flops(dims: mp.Dims, row_offset: int, query_tokens: int) -> dict[str, Any]:
    """Documented conservative useful FLOP model for rek_gated_mla_fused_kernel ALONE.

    Counts ONLY mathematically useful operations over valid unmasked causal coordinates:
    - Excludes final wo matmul (outside kernel), tile padding (BLOCK_K/L/S/V), index/mask ops,
      and online-softmax tile rescaling overhead (alpha).
    - Uses standard 2*K FLOPs per length-K dot product; counts transcendental exp as 1 FLOP each.
    """
    md._validate_dims(dims)
    if type(row_offset) is not int or type(query_tokens) is not int:
        raise ContractError("row_offset and query_tokens must be int")
    if query_tokens < 1 or row_offset < 0 or row_offset + query_tokens > dims.tokens:
        raise ContractError(f"invalid slice row_offset={row_offset}, query_tokens={query_tokens} for tokens={dims.tokens}")

    s, h, q, L, ds, dv = dims.tokens, dims.heads, query_tokens, dims.latent, dims.shared, dims.value
    valid_pairs_per_head = sum(min(s, row_offset + qi + 1) for qi in range(q))
    valid_pairs = h * valid_pairs_per_head

    score_latent = 2 * valid_pairs * L          # q_lat @ c^T
    score_shared = 2 * valid_pairs * ds         # qs @ ks^T
    score_scale = valid_pairs                   # * scale
    softmax_core = 3 * valid_pairs + h * q * L  # (sub max, exp, sum) + acc_lat / l_i
    pv_latent = 2 * valid_pairs * L             # p @ c
    wuv_proj = 2 * h * q * L * dv               # o_lat @ wuv
    sigmoid_gate = 4 * h * q * dv               # conservative (exp, +1, div, mul) per channel

    dot_flops = score_latent + score_shared + pv_latent + wuv_proj
    elem_flops = score_scale + softmax_core + sigmoid_gate
    total_flops = dot_flops + elem_flops

    # Logical bytes of kernel-touched tensors ONLY (for reference; NOT measured DRAM traffic)
    kernel_logical_read_bytes = 4 * (h * q * L + h * q * ds + s * L + s * ds + h * L * dv + q * h * dv)
    kernel_logical_write_bytes = 4 * (q * h * dv)
    return {
        "valid_causal_pairs_per_head": int(valid_pairs_per_head),
        "valid_causal_pairs_total": int(valid_pairs),
        "breakdown_flops": {
            "score_latent_2L": int(score_latent),
            "score_shared_2Ds": int(score_shared),
            "score_scale": int(score_scale),
            "softmax_conservative": int(softmax_core),
            "pv_latent_2L": int(pv_latent),
            "wuv_projection_2LDv": int(wuv_proj),
            "sigmoid_gate_4Dv": int(sigmoid_gate),
        },
        "dot_product_flops": int(dot_flops),
        "elementwise_flops": int(elem_flops),
        "total_useful_flops": int(total_flops),
        "excludes": ["final_wo_matmul", "tile_padding", "online_softmax_alpha_rescaling", "address_and_mask_ops"],
        "kernel_logical_bytes_not_dram": {
            "read_bytes": int(kernel_logical_read_bytes),
            "write_bytes": int(kernel_logical_write_bytes),
            "total_bytes": int(kernel_logical_read_bytes + kernel_logical_write_bytes),
            "is_dram_counter": False,
        },
    }


def _check_optional_counter(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise ContractError(f"{name} must be a finite non-negative number")
    return float(val)


def evaluate_roofline(
    *,
    useful_flops: int,
    kernel_median_us: float | None,
    empirical_fp32_tflops: float | None,
    empirical_dram_bw_gb_s: float | None,
    dram_read_bytes: float | None = None,
    dram_write_bytes: float | None = None,
    counter_source: str | None = None,
    timer_limited: bool = False,
    validation_passed: bool | None = None,
) -> dict[str, Any]:
    """Fail-closed empirical roofline evaluation requiring measured DRAM read/write counters.

    Never claims 90% from runtime ratios, datasheet peaks, or logical-byte proxies.
    """
    if type(useful_flops) is not int or useful_flops <= 0:
        raise ContractError("useful_flops must be a positive int")
    r_bytes = _check_optional_counter(dram_read_bytes, "dram_read_bytes")
    w_bytes = _check_optional_counter(dram_write_bytes, "dram_write_bytes")
    if (r_bytes is None) != (w_bytes is None):
        raise ContractError("provide both dram_read_bytes and dram_write_bytes, or neither")

    if (
        kernel_median_us is None
        or empirical_fp32_tflops is None
        or empirical_dram_bw_gb_s is None
        or kernel_median_us <= 0.0
        or empirical_fp32_tflops <= 0.0
        or empirical_dram_bw_gb_s <= 0.0
    ):
        return {
            "status": "abstained_missing_measurements",
            "roofline_verdict": "abstained",
            "meets_90pct_roofline": False,
            "reason": "Kernel timing and empirical FP32/DRAM calibration are required before roofline evaluation.",
            "achieved_tflops": None,
            "arithmetic_intensity_flops_per_byte": None,
            "empirical_ridge_point_flops_per_byte": None,
            "roofline_ceiling_tflops": None,
            "pct_of_empirical_roofline": None,
            "bound_regime": None,
            "dram_counters": {"provided": False, "read_bytes": r_bytes, "write_bytes": w_bytes, "source": counter_source},
        }

    sec = float(kernel_median_us) * 1e-6
    achieved_tflops = float(useful_flops) / sec / 1e12
    ridge = (float(empirical_fp32_tflops) * 1e12) / (float(empirical_dram_bw_gb_s) * 1e9)
    pct_fp32_peak = 100.0 * achieved_tflops / float(empirical_fp32_tflops)

    if r_bytes is None or w_bytes is None:
        return {
            "status": "abstained_missing_dram_counters",
            "roofline_verdict": "abstained",
            "meets_90pct_roofline": False,
            "reason": (
                "Fail-closed: measured external DRAM read/write counters (e.g. ncu dram__bytes_read.sum "
                "and dram__bytes_write.sum) were not supplied. Runtime ratios and logical tensor bytes "
                "cannot establish a roofline percentage or 90% claim."
            ),
            "achieved_tflops": achieved_tflops,
            "pct_of_empirical_fp32_peak_compute_only": pct_fp32_peak,
            "arithmetic_intensity_flops_per_byte": None,
            "empirical_ridge_point_flops_per_byte": float(ridge),
            "roofline_ceiling_tflops": None,
            "pct_of_empirical_roofline": None,
            "bound_regime": "unknown_without_dram_counters",
            "dram_counters": {"provided": False, "read_bytes": None, "write_bytes": None, "source": None},
        }

    total_dram = r_bytes + w_bytes
    if total_dram <= 0.0:
        raise ContractError("dram_read_bytes + dram_write_bytes must be > 0 when counters are supplied")

    ai = float(useful_flops) / total_dram
    mem_ceiling_tflops = (ai * float(empirical_dram_bw_gb_s) * 1e9) / 1e12
    roofline_ceiling = min(float(empirical_fp32_tflops), mem_ceiling_tflops)
    bound_regime = "memory_bound" if mem_ceiling_tflops < float(empirical_fp32_tflops) else "compute_bound"
    achieved_bw_gb_s = total_dram / sec / 1e9
    pct_roofline = 100.0 * achieved_tflops / roofline_ceiling
    warning = None
    if pct_roofline > 100.0:
        warning = "achieved_exceeds_empirical_ceiling_verify_counters_and_l2_residency"
    if validation_passed is not True:
        verdict = "abstained_missing_or_failed_validation"
        meets_90 = False
        verdict_reason = "validation_missing_or_failed"
    elif timer_limited:
        verdict = "inconclusive_timer_limited"
        meets_90 = False
        verdict_reason = "timer_limited_block_duration"
    elif pct_roofline > 100.0:
        verdict = "inconclusive_exceeds_100pct_ceiling"
        meets_90 = False
        verdict_reason = "achieved_exceeds_100pct_empirical_ceiling"
    else:
        verdict = "ge_90pct_empirical_roofline" if pct_roofline >= 90.0 else "below_90pct_empirical_roofline"
        meets_90 = bool(pct_roofline >= 90.0)
        verdict_reason = None

    return {
        "status": "evaluated_with_external_dram_counters",
        "roofline_verdict": verdict,
        "meets_90pct_roofline": meets_90,
        "validation_passed": validation_passed is True,
        "timer_limited": bool(timer_limited),
        "reason": verdict_reason,
        "warning": warning,
        "achieved_tflops": achieved_tflops,
        "achieved_dram_gb_s": achieved_bw_gb_s,
        "pct_of_empirical_fp32_peak_compute_only": pct_fp32_peak,
        "arithmetic_intensity_flops_per_byte": ai,
        "empirical_ridge_point_flops_per_byte": float(ridge),
        "memory_ceiling_tflops": mem_ceiling_tflops,
        "compute_ceiling_tflops": float(empirical_fp32_tflops),
        "roofline_ceiling_tflops": roofline_ceiling,
        "pct_of_empirical_roofline": pct_roofline,
        "bound_regime": bound_regime,
        "dram_counters": {
            "provided": True,
            "read_bytes": r_bytes,
            "write_bytes": w_bytes,
            "total_bytes": total_dram,
            "source": counter_source or "external_cli_argument",
        },
    }


def _timing_summary_us(samples_us: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_us, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    p10, p90 = np.percentile(arr, [10.0, 90.0])
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n_blocks": int(arr.size),
        "median_us": med,
        "mean_us": float(np.mean(arr)),
        "std_us": std,
        "cv": float(std / max(med, 1e-12)),
        "iqr_us": float(q75 - q25),
        "p10_us": float(p10),
        "p90_us": float(p90),
        "min_us": float(np.min(arr)),
        "max_us": float(np.max(arr)),
    }


def _calibrate_streaming_copy(torch: Any, dev: Any, l2_bytes: int | None, copy_mb: int, blocks: int) -> dict[str, Any]:
    """Empirical DRAM streaming copy calibration using buffers much larger than L2 (counts read + write)."""
    if type(copy_mb) is not int or copy_mb < 1 or copy_mb > 2048:
        raise ContractError("copy_mb must be an int in [1, 2048]")
    n_bytes = copy_mb * 1024 * 1024
    n_elems = n_bytes // 4
    src = torch.ones(n_elems, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    try:
        for _ in range(5):
            dst.copy_(src)
        torch.cuda.synchronize()
        us = []
        for _ in range(blocks):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record()
            dst.copy_(src)
            en.record()
            torch.cuda.synchronize()
            us.append(float(st.elapsed_time(en)) * 1000.0)
    finally:
        del src, dst
        torch.cuda.empty_cache()

    stats = _timing_summary_us(us)
    rw_bytes = 2 * n_bytes  # count BOTH read and write
    bw_gb_s = float(rw_bytes / max(stats["median_us"] * 1e-6, 1e-12) / 1e9)
    return {
        "buffer_bytes_each": int(n_bytes),
        "total_footprint_bytes": int(rw_bytes),
        "counted_rw_bytes_per_copy": int(rw_bytes),
        "l2_cache_bytes": int(l2_bytes) if l2_bytes is not None else None,
        "footprint_over_l2_ratio": (float(rw_bytes / l2_bytes) if (l2_bytes and l2_bytes > 0) else None),
        "exceeds_l2_2x": bool(l2_bytes is not None and l2_bytes > 0 and rw_bytes > 2 * l2_bytes),
        "measured_dram_bw_gb_s": bw_gb_s,
        "timing_us": stats,
    }


def _calibrate_fp32_gemm(torch: Any, dev: Any, gemm_n: int, blocks: int) -> dict[str, Any]:
    """Empirical FP32 (TF32 disabled) square GEMM throughput calibration with large >L2 matrices."""
    if type(gemm_n) is not int or gemm_n < 256 or gemm_n > 16384:
        raise ContractError("gemm_n must be an int in [256, 16384]")
    a = torch.full((gemm_n, gemm_n), 0.01, dtype=torch.float32, device=dev)
    b = torch.full((gemm_n, gemm_n), 0.01, dtype=torch.float32, device=dev)
    c = torch.empty((gemm_n, gemm_n), dtype=torch.float32, device=dev)
    try:
        for _ in range(5):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        us = []
        for _ in range(blocks):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record()
            torch.matmul(a, b, out=c)
            en.record()
            torch.cuda.synchronize()
            us.append(float(st.elapsed_time(en)) * 1000.0)
    finally:
        del a, b, c
        torch.cuda.empty_cache()

    stats = _timing_summary_us(us)
    flops = 2 * gemm_n * gemm_n * gemm_n
    tflops = float(flops / max(stats["median_us"] * 1e-6, 1e-12) / 1e12)
    return {
        "gemm_n": int(gemm_n),
        "total_matrix_bytes": int(3 * gemm_n * gemm_n * 4),
        "flops_per_gemm": int(flops),
        "tf32_disabled": True,
        "measured_fp32_tflops": tflops,
        "timing_us": stats,
    }


def _make_kernel_launcher(
    triton: Any,
    tl_mod: Any,
    gt: dict[str, Any],
    out_gated: Any,
    dims: mp.Dims,
    row_offset: int,
    q_len: int,
    scale: float,
    num_warps: int = 4,
):
    """Build zero-allocation fused kernel launcher matching rek.mla_device.run_triton_mla_cuda exactly."""
    if type(num_warps) is not int or num_warps not in VALID_NUM_WARPS:
        raise ContractError(f"num_warps must be one of {VALID_NUM_WARPS}, got {num_warps!r}")
    kernel = md._get_triton_kernel(triton, tl_mod)
    q_lat, qs, c, ks, wuv, gate_logits = gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"]
    h, n_keys, n_lat, n_shared, n_val = dims.heads, dims.tokens, dims.latent, dims.shared, dims.value
    grid = (q_len, h)
    strides = (
        q_lat.stride(0), q_lat.stride(1), qs.stride(0), qs.stride(1),
        c.stride(0), ks.stride(0), wuv.stride(0), wuv.stride(1),
        gate_logits.stride(0), gate_logits.stride(1), out_gated.stride(0), out_gated.stride(1),
    )
    block_l = max(8, triton.next_power_of_2(n_lat))
    block_s = max(8, triton.next_power_of_2(n_shared))
    block_v = max(8, triton.next_power_of_2(n_val))
    scale_f = float(scale)

    def launch() -> None:
        kernel[grid](
            q_lat, qs, c, ks, wuv, gate_logits, out_gated,
            *strides,
            n_keys, n_lat, n_shared, n_val, row_offset, scale_f,
            BLOCK_K=16, BLOCK_L=block_l, BLOCK_S=block_s, BLOCK_V=block_v, num_warps=num_warps,
        )

    launch_meta = {
        "kernel_name": md.KERNEL_NAME,
        "grid": list(grid),
        "constexprs": {"BLOCK_K": 16, "BLOCK_L": block_l, "BLOCK_S": block_s, "BLOCK_V": block_v},
        "num_warps": num_warps,
    }
    return launch, launch_meta


def _time_cuda_graph(
    torch: Any,
    dev: Any,
    launch_fn: Any,
    out_gated: Any,
    ref_gated: np.ndarray,
    q_len: int,
    channels: int,
    *,
    warmup: int,
    graph_launches: int,
    blocks: int,
    replays_per_block: int,
) -> dict[str, Any]:
    """Capture ONLY launch_fn in a CUDA graph (no allocations, no fill, no wo matmul) and time replays."""
    cap_stream = torch.cuda.Stream(device=dev)
    cap_stream.wait_stream(torch.cuda.current_stream(device=dev))
    with torch.cuda.stream(cap_stream):
        for _ in range(max(3, warmup)):
            launch_fn()
    torch.cuda.current_stream(device=dev).wait_stream(cap_stream)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        for _ in range(graph_launches):
            launch_fn()
    torch.cuda.synchronize()

    # Verify captured graph replay overwrites NaN-prefilled out_gated accurately
    out_gated.fill_(float("nan"))
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    replay_cmp = compare(ref_gated, out_gated.reshape(q_len, channels).detach().cpu().numpy(), path="gpu")
    if not replay_cmp["pass"]:
        return {
            "graph_replay_verified": False,
            "graph_replay_gated_compare": replay_cmp,
            "timing_us": None,
        }

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    per_kernel_us = []
    block_ms_list = []
    total_kernels_per_block = replays_per_block * graph_launches
    for _ in range(blocks):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(replays_per_block):
            g.replay()
        en.record()
        torch.cuda.synchronize()
        b_ms = float(st.elapsed_time(en))
        block_ms_list.append(b_ms)
        per_kernel_us.append((b_ms * 1000.0) / total_kernels_per_block)

    stats = _timing_summary_us(per_kernel_us)
    return {
        "graph_replay_verified": True,
        "graph_replay_gated_compare": replay_cmp,
        "graph_launches_per_replay": int(graph_launches),
        "replays_per_block": int(replays_per_block),
        "kernels_per_block": int(total_kernels_per_block),
        "median_block_ms": float(np.median(block_ms_list)),
        "timer_limited": bool(float(np.median(block_ms_list)) < 0.5),
        "timing_us": stats,
    }


def run_roofline(
    *,
    profile_mode: str = "graph",
    shape: str = DEFAULT_SHAPE,
    mode: str = "prefill",
    seed: int = 7,
    tokens: int | None = None,
    model: int | None = None,
    heads: int | None = None,
    latent: int | None = None,
    content: int | None = None,
    shared: int | None = None,
    value: int | None = None,
    row_offset: int | None = None,
    query_tokens: int | None = None,
    warmup: int = 10,
    graph_launches: int = 50,
    blocks: int = 30,
    replays_per_block: int = 4,
    copy_mb: int = 256,
    gemm_n: int = 4096,
    cal_blocks: int = 15,
    num_warps: int = 4,
    dram_read_bytes: float | None = None,
    dram_write_bytes: float | None = None,
    counter_source: str | None = None,
) -> dict[str, Any]:
    """Run RTX 4090 fused-kernel validation, calibration, graph/ncu profiling, and fail-closed roofline."""
    if profile_mode not in PROFILE_MODES:
        raise ContractError(f"profile_mode must be one of {PROFILE_MODES}, got {profile_mode!r}")
    if type(num_warps) is not int or num_warps not in VALID_NUM_WARPS:
        raise ContractError(f"num_warps must be one of {VALID_NUM_WARPS}, got {num_warps!r}")
    for name, val, lo in (
        ("warmup", warmup, 0), ("graph_launches", graph_launches, 1),
        ("blocks", blocks, 2), ("replays_per_block", replays_per_block, 1), ("cal_blocks", cal_blocks, 2),
    ):
        if type(val) is not int or val < lo:
            raise ContractError(f"{name} must be an int >= {lo}")
    # Validate counter arguments upfront even on CPU hosts
    r_cnt = _check_optional_counter(dram_read_bytes, "dram_read_bytes")
    w_cnt = _check_optional_counter(dram_write_bytes, "dram_write_bytes")
    if (r_cnt is None) != (w_cnt is None):
        raise ContractError("provide both dram_read_bytes and dram_write_bytes, or neither")
    if r_cnt is not None and w_cnt is not None and (r_cnt + w_cnt) <= 0.0:
        raise ContractError("dram_read_bytes + dram_write_bytes must be > 0 when counters are supplied")

    dims = resolve_dims(shape, tokens=tokens, model=model, heads=heads, latent=latent, content=content, shared=shared, value=value)
    fx = mprof.make_profile_fixture(dims, seed, mode, row_offset=row_offset, query_tokens=query_tokens)
    flops_model = conservative_useful_flops(dims, fx["row_offset"], fx["query_tokens"])
    host = {
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }

    ok, reason, torch, triton, tl_mod = md._probe_cuda_stack()
    if not ok:
        rep: dict[str, Any] = {
            "schema": SCHEMA,
            "status": "blocked",
            "reason": reason,
            "profile_mode": profile_mode,
            "gpu_executed": False,
            "kernel_name": md.KERNEL_NAME,
            "seed": seed,
            "shape": shape,
            "mode": mode,
            "dims": asdict(dims),
            "row_offset": fx["row_offset"],
            "query_tokens": fx["query_tokens"],
            "fixture_digest": fx["fixture_digest"],
            "useful_flops_model": flops_model,
            "host": host,
            "device": None,
            "validation": None,
            "calibration": None,
            "graph_timing": None,
            "ncu_launch": None,
            "roofline": evaluate_roofline(
                useful_flops=flops_model["total_useful_flops"],
                kernel_median_us=None,
                empirical_fp32_tflops=None,
                empirical_dram_bw_gb_s=None,
                dram_read_bytes=r_cnt,
                dram_write_bytes=w_cnt,
                counter_source=counter_source,
            ),
        }
        rep["digest"] = record_digest("rek.mla_roofline", rep, exclude="digest")
        return rep

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    l2_bytes = getattr(props, "L2_cache_size", None)
    device_meta = {
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "l2_cache_bytes": int(l2_bytes) if l2_bytes is not None else None,
        "total_memory_bytes": int(props.total_memory),
        "free_memory_bytes": int(free_b),
        "reported_total_bytes": int(total_b),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "fp32_matmul_tf32_disabled": True,
    }

    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    cudnn_b = getattr(torch.backends, "cudnn", None)
    prev_cudnn_tf32 = bool(getattr(cudnn_b, "allow_tf32", False)) if cudnn_b is not None else None
    get_prec = getattr(torch, "get_float32_matmul_precision", None)
    set_prec = getattr(torch, "set_float32_matmul_precision", None)
    prev_prec = get_prec() if callable(get_prec) else None

    torch.backends.cuda.matmul.allow_tf32 = False
    if cudnn_b is not None and hasattr(cudnn_b, "allow_tf32"):
        cudnn_b.allow_tf32 = False
    if callable(set_prec):
        set_prec("highest")

    validation: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    graph_timing: dict[str, Any] | None = None
    ncu_launch: dict[str, Any] | None = None
    launch_meta: dict[str, Any] | None = None

    try:
        if profile_mode in ("graph", "calibrate"):
            copy_cal = _calibrate_streaming_copy(torch, dev, l2_bytes, copy_mb=copy_mb, blocks=cal_blocks)
            gemm_cal = _calibrate_fp32_gemm(torch, dev, gemm_n=gemm_n, blocks=cal_blocks)
            calibration = {
                "streaming_copy": copy_cal,
                "fp32_no_tf32_gemm": gemm_cal,
                "empirical_ridge_point_flops_per_byte": float(
                    (gemm_cal["measured_fp32_tflops"] * 1e12) / (copy_cal["measured_dram_bw_gb_s"] * 1e9)
                ),
            }

        if profile_mode in ("graph", "ncu"):
            gt = {k: torch.from_numpy(v).to(dev, non_blocking=False).contiguous() for k, v in fx["tensors"].items()}
            out_gated = torch.full((fx["query_tokens"], dims.heads, dims.value), float("nan"), dtype=torch.float32, device=dev)
            torch.cuda.synchronize()
            md._check_cuda_inputs(
                torch, gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"]
            )
            launch_fn, launch_meta = _make_kernel_launcher(
                triton, tl_mod, gt, out_gated, dims, fx["row_offset"], fx["query_tokens"], fx["scale"], num_warps=num_warps
            )

            # Validate BOTH intermediate gated output AND final wo output against float64 CPU reference
            launch_fn()
            torch.cuda.synchronize()
            gated_2d = out_gated.reshape(fx["query_tokens"], dims.channels)
            out_final = torch.matmul(gated_2d, gt["wo"])
            torch.cuda.synchronize()
            cmp_gated = compare(fx["ref_gated"], gated_2d.detach().cpu().numpy(), path="gpu")
            cmp_out = compare(fx["ref_out"], out_final.detach().cpu().numpy(), path="gpu")
            val_ok = bool(cmp_gated["pass"] and cmp_out["pass"])
            validation = {
                "gated_compare": cmp_gated,
                "out_compare": cmp_out,
                "passed": val_ok,
            }

            if val_ok and profile_mode == "graph":
                graph_timing = _time_cuda_graph(
                    torch, dev, launch_fn, out_gated, fx["ref_gated"], fx["query_tokens"], dims.channels,
                    warmup=warmup, graph_launches=graph_launches, blocks=blocks, replays_per_block=replays_per_block,
                )
            elif val_ok and profile_mode == "ncu":
                nvtx = getattr(torch.cuda, "nvtx", None)
                torch.cuda.synchronize()
                if nvtx is not None and hasattr(nvtx, "range_push"):
                    nvtx.range_push("rek_gated_mla_fused_target")
                launch_fn()
                if nvtx is not None and hasattr(nvtx, "range_pop"):
                    nvtx.range_pop()
                torch.cuda.synchronize()
                ncu_launch = {
                    "kernel_name": md.KERNEL_NAME,
                    "validation_launches": 1,
                    "target_launches": 1,
                    "total_kernel_launches": 2,
                    "nvtx_range": "rek_gated_mla_fused_target",
                    "ncu_filter_hint": f"ncu --kernel-name {md.KERNEL_NAME} --launch-skip 1 --launch-count 1",
                }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if cudnn_b is not None and prev_cudnn_tf32 is not None and hasattr(cudnn_b, "allow_tf32"):
            cudnn_b.allow_tf32 = prev_cudnn_tf32
        if callable(set_prec) and prev_prec is not None:
            set_prec(prev_prec)

    kernel_med_us = (
        graph_timing["timing_us"]["median_us"]
        if (graph_timing is not None and graph_timing.get("timing_us") is not None)
        else None
    )
    graph_timer_limited = bool(graph_timing.get("timer_limited", False)) if graph_timing is not None else False
    val_verified = bool(
        validation is not None
        and validation.get("passed") is True
        and (graph_timing is None or graph_timing.get("graph_replay_verified") is True)
    )
    emp_tflops = calibration["fp32_no_tf32_gemm"]["measured_fp32_tflops"] if calibration else None
    emp_bw = calibration["streaming_copy"]["measured_dram_bw_gb_s"] if calibration else None
    roofline = evaluate_roofline(
        useful_flops=flops_model["total_useful_flops"],
        kernel_median_us=kernel_med_us,
        empirical_fp32_tflops=emp_tflops,
        empirical_dram_bw_gb_s=emp_bw,
        dram_read_bytes=r_cnt,
        dram_write_bytes=w_cnt,
        counter_source=counter_source,
        timer_limited=graph_timer_limited,
        validation_passed=val_verified,
    )

    val_passed = True if validation is None else bool(validation["passed"])
    graph_ok = True if graph_timing is None else bool(graph_timing.get("graph_replay_verified", False))
    all_ok = val_passed and graph_ok
    rep = {
        "schema": SCHEMA,
        "status": "ok" if all_ok else "failed_verification",
        "reason": None if all_ok else "gpu_validation_or_graph_replay_failed",
        "profile_mode": profile_mode,
        "gpu_executed": True,
        "kernel_name": md.KERNEL_NAME,
        "launch_meta": launch_meta,
        "seed": seed,
        "shape": shape,
        "mode": mode,
        "dims": asdict(dims),
        "row_offset": fx["row_offset"],
        "query_tokens": fx["query_tokens"],
        "fixture_digest": fx["fixture_digest"],
        "useful_flops_model": flops_model,
        "host": host,
        "device": device_meta,
        "validation": validation,
        "calibration": calibration,
        "graph_timing": graph_timing,
        "ncu_launch": ncu_launch,
        "roofline": roofline,
    }
    rep["digest"] = record_digest("rek.mla_roofline", rep, exclude="digest")
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python tools/mla_roofline.py",
        description="Optional RTX 4090 CUDA-graph / Nsight Compute roofline harness for rek_gated_mla_fused_kernel.",
    )
    p.add_argument("--profile-mode", choices=PROFILE_MODES, default="graph")
    p.add_argument("--shape", choices=sorted(SHAPE_CATALOG), default=DEFAULT_SHAPE)
    p.add_argument("--mode", choices=mprof.PROFILE_MODES, default="prefill")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tokens", type=int, default=None)
    p.add_argument("--model", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--latent", type=int, default=None)
    p.add_argument("--content", type=int, default=None)
    p.add_argument("--shared", type=int, default=None)
    p.add_argument("--value", type=int, default=None)
    p.add_argument("--row-offset", type=int, default=None)
    p.add_argument("--query-tokens", type=int, default=None)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--graph-launches", type=int, default=50)
    p.add_argument("--blocks", type=int, default=30)
    p.add_argument("--replays-per-block", type=int, default=4)
    p.add_argument("--copy-mb", type=int, default=256)
    p.add_argument("--gemm-n", type=int, default=4096)
    p.add_argument("--cal-blocks", type=int, default=15)
    p.add_argument("--num-warps", type=int, choices=VALID_NUM_WARPS, default=4)
    p.add_argument("--dram-read-bytes", type=float, default=None)
    p.add_argument("--dram-write-bytes", type=float, default=None)
    p.add_argument("--counter-source", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        rep = run_roofline(
            profile_mode=args.profile_mode,
            shape=args.shape,
            mode=args.mode,
            seed=args.seed,
            tokens=args.tokens,
            model=args.model,
            heads=args.heads,
            latent=args.latent,
            content=args.content,
            shared=args.shared,
            value=args.value,
            row_offset=args.row_offset,
            query_tokens=args.query_tokens,
            warmup=args.warmup,
            graph_launches=args.graph_launches,
            blocks=args.blocks,
            replays_per_block=args.replays_per_block,
            copy_mb=args.copy_mb,
            gemm_n=args.gemm_n,
            cal_blocks=args.cal_blocks,
            num_warps=args.num_warps,
            dram_read_bytes=args.dram_read_bytes,
            dram_write_bytes=args.dram_write_bytes,
            counter_source=args.counter_source,
        )
    except ContractError as exc:
        sys.stdout.write(json.dumps({"schema": SCHEMA, "status": "error", "error": str(exc)}, sort_keys=True, indent=2) + "\n")
        return EXIT_CONTRACT
    sys.stdout.write(json.dumps(rep, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if rep["status"] == "blocked":
        return EXIT_BACKEND_UNAVAILABLE
    return EXIT_OK if rep["status"] == "ok" else EXIT_VERIFY_FAILED


if __name__ == "__main__":
    raise SystemExit(main())

"""Opt-in paired GPU profiling benchmark for Gated MLA: compares the Triton fused causal
latent attention path (rek.mla_device.run_triton_mla_cuda) against an optimized PyTorch
SDPA FP32 comparator (torch.nn.functional.scaled_dot_product_attention) over identical
preprojected FP32 inputs, full causal + shared NoPE key semantics (including offset decode),
per-channel sigmoid gating, and GPU FP32 output projection.

Both arms are validated against the independent explicit float64 CPU reference using
unchanged rek.contracts.compare(..., path="gpu") gates before and after timing.
Uses seeded randomized balanced AB/BA paired CUDA-event blocks analyzed with
rek.evaluation.timing_stats.analyze_shape, reports dispatch limitations, and abstains from
hardware roofline claims without calibrated evidence.

CLI: python -m rek.mla_profile
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict
from typing import Any, Callable

import numpy as np

from rek import mla_device as md
from rek import mla_probe as mp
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
from rek.evaluation.timing_stats import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, REQUIRED_PAIRS, analyze_shape

SCHEMA = "rek.mla_profile/1"
PROFILE_MODES = ("prefill", "decode", "offset_decode")
BASELINE_NAME = "pytorch_sdpa_mla_fp32"
CANDIDATE_NAME = "triton_fused_mla_fp32"

PROFILE_SHAPES: tuple[tuple[str, mp.Dims], ...] = (
    ("mla_probe_default", mp.Dims()),
    ("mla_synthetic_64", mp.Dims(tokens=64, model=64, heads=8, latent=64, content=16, shared=8, value=16)),
    ("mla_synthetic_256", mp.Dims(tokens=256, model=64, heads=8, latent=64, content=16, shared=8, value=16)),
)

SHAPE_PRESETS: dict[str, tuple[str, ...]] = {
    "default": ("mla_probe_default",),
    "medium": ("mla_probe_default", "mla_synthetic_64"),
    "all": ("mla_probe_default", "mla_synthetic_64", "mla_synthetic_256"),
}

DISPATCH_LIMITATIONS: tuple[str, ...] = (
    "Launch-inclusive CUDA events bracket repeated host-dispatched Python calls; durations include Python/PyTorch/Triton launch overhead, per-call tensor allocations (e.g., NaN output prefill in Triton; concat and offset mask construction in SDPA), and device kernel time combined.",
    "Preprojected FP32 scope only: input projections (wq, wqs, wdkv, wks, wg), latent query absorption (q @ wuk.T), and KV cache management sit outside the timed boundary.",
    "SDPA backend selection (memory-efficient vs. math on FP32 with asymmetric K/V head dims L+Ds != L) is governed by PyTorch runtime dispatch; kernel-level profiler traces are not captured during paired timing.",
    "Paired intervals describe within-session comparison on one reserved GPU for small synthetic shapes and do not establish cross-machine, full-model, or accelerator-general speed claims.",
)

ROOFLINE_ABSTENTION: dict[str, Any] = {
    "status": "abstained",
    "roofline_claimed": False,
    "reason": (
        "No calibrated DRAM, L2, or compute roofline measurement is performed. Small synthetic "
        "MLA working sets fit inside GPU L2 cache, so neither datasheet peak bandwidth nor small "
        "copy microbenchmarks establish a valid speed-of-light percentage."
    ),
}


def _derive_seed(base_seed: int, *tags: object) -> int:
    h = hashlib.sha256()
    h.update(str(base_seed).encode("utf-8"))
    for tag in tags:
        b = str(tag).encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return int.from_bytes(h.digest()[:8], "big")


def _default_offset_slice(dims: mp.Dims) -> tuple[int, int]:
    """Return a valid (row_offset, query_tokens) for offset_decode leaving strict future keys when possible."""
    if dims.tokens < 3:
        return max(0, dims.tokens - 1), 1
    row_offset = max(1, (dims.tokens * 3) // 4 - 1)
    if dims.tokens <= 12:
        row_offset = dims.tokens // 2
        q_len = max(1, min(2, dims.tokens - row_offset - 1))
    else:
        q_len = max(1, min(4, dims.tokens - row_offset - 1))
    if row_offset + q_len >= dims.tokens:
        row_offset = max(0, dims.tokens - 2)
        q_len = 1
    return row_offset, q_len


def make_profile_fixture(
    dims: mp.Dims,
    seed: int,
    mode: str = "prefill",
    *,
    row_offset: int | None = None,
    query_tokens: int | None = None,
) -> dict[str, Any]:
    """Build deterministic preprojected FP32 inputs and independent float64 CPU reference
    supporting prefill, single-query end-of-cache decode, and general offset decode."""
    md._validate_dims(dims)
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a non-negative int")
    if mode not in PROFILE_MODES:
        raise ContractError(f"mode must be one of {PROFILE_MODES}, got {mode!r}")

    if mode == "prefill":
        eff_offset = 0 if row_offset is None else row_offset
        eff_q = dims.tokens if query_tokens is None else query_tokens
    elif mode == "decode":
        eff_offset = (dims.tokens - 1) if row_offset is None else row_offset
        eff_q = 1 if query_tokens is None else query_tokens
    else:
        def_off, def_q = _default_offset_slice(dims)
        eff_offset = def_off if row_offset is None else row_offset
        eff_q = def_q if query_tokens is None else query_tokens

    if type(eff_offset) is not int or type(eff_q) is not int:
        raise ContractError("row_offset and query_tokens must be int")
    if eff_q < 1 or eff_offset < 0 or eff_offset + eff_q > dims.tokens:
        raise ContractError(f"invalid slice row_offset={eff_offset}, query_tokens={eff_q} for tokens={dims.tokens}")

    weights = mp.make_weights(dims, "channel", seed)
    x = mp.make_inputs(dims, seed + 1)
    ref_full = mp.explicit_reference(x, weights, "channel", dims)
    q_slice = slice(eff_offset, eff_offset + eff_q)

    w32, x32 = mp.cast(weights, np.float32), np.ascontiguousarray(x, dtype=np.float32)
    q, qs, c, ks = mp.projections(x32, w32)
    q_sub = q[q_slice]
    tensors = {
        "q_lat": np.ascontiguousarray(np.einsum("qhc,hlc->hql", q_sub, w32["wuk"]), dtype=np.float32),
        "qs": np.ascontiguousarray(qs[q_slice].transpose(1, 0, 2), dtype=np.float32),
        "c": np.ascontiguousarray(c, dtype=np.float32),
        "ks": np.ascontiguousarray(ks, dtype=np.float32),
        "wuv": np.ascontiguousarray(w32["wuv"], dtype=np.float32),
        "gate_logits": np.ascontiguousarray(
            (x32[q_slice] @ w32["wg"]).reshape(eff_q, dims.heads, dims.value), dtype=np.float32
        ),
        "wo": np.ascontiguousarray(w32["wo"], dtype=np.float32),
    }
    digest = framed_digest(
        "rek.mla_profile.fixture",
        [
            mode.encode("utf-8"),
            f"{eff_offset}:{eff_q}".encode("utf-8"),
            *[k.encode("utf-8") + tensors[k].tobytes(order="C") for k in sorted(tensors)],
        ],
    )
    in_bytes = sum(int(arr.nbytes) for arr in tensors.values())
    out_bytes = int(eff_q * dims.model * 4)
    return {
        "dims": dims,
        "mode": mode,
        "seed": seed,
        "row_offset": eff_offset,
        "query_tokens": eff_q,
        "scale": float(1.0 / math.sqrt(dims.content + dims.shared)),
        "tensors": tensors,
        "ref_gated": ref_full["gated"][q_slice],
        "ref_out": ref_full["out"][q_slice],
        "fixture_digest": digest,
        "estimated_logical_io_bytes": {
            "inputs_read_bytes": in_bytes,
            "output_write_bytes": out_bytes,
            "total_logical_bytes": in_bytes + out_bytes,
            "estimated_logical_only_not_dram_traffic": True,
        },
    }


def cpu_sdpa_algebra_eval(
    fixture: dict[str, Any],
    *,
    mask_policy: str = "exact",
    use_shared: bool = True,
    apply_gate: bool = True,
) -> np.ndarray:
    """CPU FP32 mirror of the concatenated-Q/K SDPA algebra for parity and negative-control tests.

    mask_policy:
      - "exact": exact causal semantics with row_offset (col <= row + row_offset)
      - "top_left_causal": buggy is_causal=True semantics ignoring row_offset (col <= row)
      - "unmasked": buggy no-mask semantics attending to future tokens
    """
    if mask_policy not in ("exact", "top_left_causal", "unmasked"):
        raise ContractError(f"unknown mask_policy {mask_policy!r}")
    t = fixture["tensors"]
    q_lat, qs, c, ks = t["q_lat"], t["qs"], t["c"], t["ks"]
    wuv, gate_logits, wo = t["wuv"], t["gate_logits"], t["wo"]
    heads, q_len, _ = q_lat.shape
    n_keys = c.shape[0]
    row_offset = int(fixture["row_offset"])

    if mask_policy == "exact":
        k_end = row_offset + q_len
        c_use, ks_use = c[:k_end], ks[:k_end]
        q_cat = np.concatenate((q_lat, qs), axis=-1) if use_shared else q_lat
        k_cat = np.concatenate((c_use, ks_use), axis=-1) if use_shared else c_use
        scores = np.matmul(q_cat, k_cat.T) * np.float32(fixture["scale"])
        if q_len > 1:
            r = np.arange(q_len)[:, None] + row_offset
            col = np.arange(k_end)[None, :]
            scores = np.where(col > r, np.float32(-np.inf), scores)
        v_use = c_use
    else:
        q_cat = np.concatenate((q_lat, qs), axis=-1) if use_shared else q_lat
        k_cat = np.concatenate((c, ks), axis=-1) if use_shared else c
        scores = np.matmul(q_cat, k_cat.T) * np.float32(fixture["scale"])
        if mask_policy == "top_left_causal":
            r = np.arange(q_len)[:, None]
            col = np.arange(n_keys)[None, :]
            scores = np.where(col > r, np.float32(-np.inf), scores)
        v_use = c

    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    o_lat = np.matmul(probs, v_use)
    o = np.matmul(o_lat, wuv).transpose(1, 0, 2)
    gated = (o * mp.sigmoid(gate_logits)) if apply_gate else o
    return np.ascontiguousarray(gated.reshape(q_len, heads * wuv.shape[2]) @ wo, dtype=np.float32)


def run_sdpa_mla_cuda(
    q_lat: Any,
    qs: Any,
    c: Any,
    ks: Any,
    wuv: Any,
    gate_logits: Any,
    wo: Any,
    row_offset: int,
    scale: float,
) -> Any:
    """Optimized PyTorch SDPA FP32 comparator with identical preprojected scope, full causal +
    shared NoPE key semantics (including offset decode), per-channel sigmoid gate, and wo projection."""
    ok, reason, torch, _, _ = md._probe_cuda_stack()
    if not ok:
        raise RuntimeError(f"CUDA unavailable: {reason}")
    h, q_len, n_keys, n_lat, n_shared, n_val = md._check_cuda_inputs(
        torch, q_lat, qs, c, ks, wuv, gate_logits, wo, row_offset
    )
    dev = q_lat.device
    k_end = row_offset + q_len
    c_use = c[:k_end]
    ks_use = ks[:k_end]
    q_cat = torch.cat((q_lat, qs), dim=-1).unsqueeze(0)  # (1, H, Q, L + Ds)
    k_cat = torch.cat((c_use, ks_use), dim=-1).unsqueeze(0).unsqueeze(0).expand(1, h, k_end, n_lat + n_shared)
    v_exp = c_use.unsqueeze(0).unsqueeze(0).expand(1, h, k_end, n_lat)

    if q_len == 1:
        # Keys beyond row_offset are sliced off via c[:k_end], so all remaining keys are causally valid.
        attn_mask, is_causal = None, False
    elif row_offset == 0:
        # With c[:q_len], top-left causal mask (col <= row) is exact for both full and prefix prefill.
        attn_mask, is_causal = None, True
    else:
        r = torch.arange(q_len, device=dev)[:, None] + row_offset
        col = torch.arange(k_end, device=dev)[None, :]
        # Additive float32 mask avoids bool-to-float cast and stays eligible for mem-efficient and math SDPA.
        attn_mask = torch.zeros((1, 1, q_len, k_end), dtype=torch.float32, device=dev)
        attn_mask.masked_fill_((col > r).unsqueeze(0).unsqueeze(0), float("-inf"))
        is_causal = False

    o_lat = torch.nn.functional.scaled_dot_product_attention(
        q_cat,
        k_cat,
        v_exp,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=is_causal,
        scale=float(scale),
    ).squeeze(0)  # (H, Q, L)
    o = torch.matmul(o_lat, wuv).permute(1, 0, 2)  # (Q, H, Dv)
    gated = (o * torch.sigmoid(gate_logits)).reshape(q_len, h * n_val)
    out = torch.matmul(gated, wo)
    if out.device.type != "cuda" or out.dtype != torch.float32:
        raise ContractError("unexpected SDPA output placement or dtype")
    return out


def _sdpa_backend_flags(torch: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"profiler_verified": False}
    cuda_b = getattr(getattr(torch, "backends", None), "cuda", None)
    for key, fn_name in (
        ("flash_sdp_enabled", "flash_sdp_enabled"),
        ("mem_efficient_sdp_enabled", "mem_efficient_sdp_enabled"),
        ("math_sdp_enabled", "math_sdp_enabled"),
        ("cudnn_sdp_enabled", "cudnn_sdp_enabled"),
    ):
        fn = getattr(cuda_b, fn_name, None)
        if callable(fn):
            try:
                out[key] = bool(fn())
            except Exception:
                out[key] = None
        else:
            out[key] = None
    return out


def _query_gpu_state() -> dict[str, Any]:
    fields = (
        "name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,"
        "memory.used,memory.total,clocks_throttle_reasons.active,driver_version"
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": f"exit_{proc.returncode}"}
        vals = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
        keys = fields.split(",")
        state: dict[str, Any] = {"available": True, **dict(zip(keys, vals))}
        return state
    except Exception as exc:
        return {"available": False, "error": type(exc).__name__}


def _make_pair_orders(n_pairs: int, order_seed: int) -> list[str]:
    if type(n_pairs) is not int or n_pairs < 2 or n_pairs % 2 != 0:
        raise ContractError("pairs must be an even int >= 2")
    orders = ["AB"] * (n_pairs // 2) + ["BA"] * (n_pairs // 2)
    rng = np.random.Generator(np.random.PCG64(order_seed))
    rng.shuffle(orders)
    return orders


def _calibrate_paired_reps(
    torch: Any,
    base_fn: Callable[[], Any],
    cand_fn: Callable[[], Any],
    target_block_ms: float,
    max_reps: int = 10_000,
) -> tuple[int, bool]:
    """Choose one equal repetition count targeting >= target_block_ms for the faster arm."""
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    base_fn()
    e0.record()
    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s1.record()
    cand_fn()
    e1.record()
    torch.cuda.synchronize()
    b_ms = max(float(s0.elapsed_time(e0)), 1e-4)
    c_ms = max(float(s1.elapsed_time(e1)), 1e-4)
    faster_ms = min(b_ms, c_ms)
    reps = max(1, min(max_reps, int(math.ceil(target_block_ms / faster_ms))))

    # Verify block duration at calibrated reps for the faster arm
    fast_fn = base_fn if b_ms <= c_ms else cand_fn
    sv, ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sv.record()
    for _ in range(reps):
        fast_fn()
    ev.record()
    torch.cuda.synchronize()
    actual_ms = float(sv.elapsed_time(ev))
    if actual_ms < target_block_ms * 0.5 and reps < max_reps:
        scale = int(math.ceil(target_block_ms / max(actual_ms, 1e-4)))
        reps = min(max_reps, max(reps + 1, reps * scale))
        sv2, ev2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sv2.record()
        for _ in range(reps):
            fast_fn()
        ev2.record()
        torch.cuda.synchronize()
        actual_ms = float(sv2.elapsed_time(ev2))

    timer_limited = actual_ms < min(0.5, target_block_ms * 0.25)
    return reps, timer_limited


def _spread_stats(vals_us: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_us, dtype=np.float64)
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


def _run_paired_cuda_events(
    torch: Any,
    base_fn: Callable[[], Any],
    cand_fn: Callable[[], Any],
    *,
    n_pairs: int,
    warmup: int,
    target_block_ms: float,
    reps: int,
    order_seed: int,
) -> tuple[list[dict[str, Any]], int, bool, dict[str, Any]]:
    for _ in range(warmup):
        base_fn()
        cand_fn()
    torch.cuda.synchronize()

    if reps > 0:
        eff_reps, timer_limited = reps, False
    else:
        eff_reps, timer_limited = _calibrate_paired_reps(torch, base_fn, cand_fn, target_block_ms)

    orders = _make_pair_orders(n_pairs, order_seed)
    pairs: list[dict[str, Any]] = []
    base_us: list[float] = []
    cand_us: list[float] = []

    for idx, order in enumerate(orders):
        sb, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sc, ec = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if order == "AB":
            sb.record()
            for _ in range(eff_reps):
                base_fn()
            eb.record()
            sc.record()
            for _ in range(eff_reps):
                cand_fn()
            ec.record()
        else:
            sc.record()
            for _ in range(eff_reps):
                cand_fn()
            ec.record()
            sb.record()
            for _ in range(eff_reps):
                base_fn()
            eb.record()
        torch.cuda.synchronize()
        b_ms = float(sb.elapsed_time(eb))
        c_ms = float(sc.elapsed_time(ec))
        if b_ms < min(0.5, target_block_ms * 0.25) or c_ms < min(0.5, target_block_ms * 0.25):
            timer_limited = True
        b_call = 1000.0 * b_ms / eff_reps
        c_call = 1000.0 * c_ms / eff_reps
        base_us.append(b_call)
        cand_us.append(c_call)
        pairs.append({
            "pair_index": idx,
            "order": order,
            "reps": eff_reps,
            "baseline_ms": b_ms,
            "candidate_ms": c_ms,
            "ratio_base_over_cand": float(b_call / max(c_call, 1e-12)),
        })

    method_dist = {
        "baseline_sdpa": _spread_stats(base_us),
        "candidate_triton": _spread_stats(cand_us),
    }
    return pairs, eff_reps, timer_limited, method_dist


def _resolve_shapes(preset: str) -> list[tuple[str, mp.Dims]]:
    if preset not in SHAPE_PRESETS:
        raise ContractError(f"unknown shapes preset {preset!r}; expected one of {sorted(SHAPE_PRESETS)}")
    wanted = set(SHAPE_PRESETS[preset])
    return [(name, dims) for name, dims in PROFILE_SHAPES if name in wanted]


def run_profile_experiment(
    seed: int = 7,
    pairs: int = REQUIRED_PAIRS,
    warmup: int = 20,
    target_block_ms: float = 5.0,
    reps: int = 0,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    shapes: str = "all",
    order_seed: int | None = None,
) -> dict[str, Any]:
    """Run opt-in paired SDPA vs. Triton CUDA profiling experiment, or return honest blocked JSON."""
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a non-negative int")
    if type(pairs) is not int or pairs < 2 or pairs % 2 != 0:
        raise ContractError("pairs must be an even int >= 2")
    if type(warmup) is not int or warmup < 0:
        raise ContractError("warmup must be an int >= 0")
    if type(reps) is not int or reps < 0:
        raise ContractError("reps must be an int >= 0")
    if type(bootstrap_samples) is not int or bootstrap_samples < 50:
        raise ContractError("bootstrap_samples must be an int >= 50")
    if (
        not isinstance(target_block_ms, (int, float))
        or isinstance(target_block_ms, bool)
        or not math.isfinite(target_block_ms)
        or target_block_ms <= 0.0
    ):
        raise ContractError("target_block_ms must be a finite positive float")
    if order_seed is not None and (type(order_seed) is not int or order_seed < 0):
        raise ContractError("order_seed must be a non-negative int")

    selected_shapes = _resolve_shapes(shapes)
    eff_order_seed = _derive_seed(seed, "pair_order") if order_seed is None else order_seed
    host = {
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    config = {
        "seed": seed,
        "order_seed": eff_order_seed,
        "pairs": pairs,
        "warmup": warmup,
        "target_block_ms": float(target_block_ms),
        "reps_override": reps,
        "bootstrap_samples": bootstrap_samples,
        "shapes_preset": shapes,
        "modes": list(PROFILE_MODES),
        "numerical_gate": {"path": "gpu", "atol": 2e-5, "rtol": 2e-4},
    }
    comparators = {
        "baseline": BASELINE_NAME,
        "candidate": CANDIDATE_NAME,
        "ratio_definition": "baseline_sdpa_us / candidate_triton_us (> 1.0 means candidate Triton faster in session)",
    }

    ok, reason, torch, triton, _ = md._probe_cuda_stack()
    if not ok:
        rep: dict[str, Any] = {
            "schema": SCHEMA,
            "status": "blocked",
            "reason": reason,
            "gpu_executed": False,
            "speed_claimed": False,
            "roofline_claimed": False,
            "roofline_abstention": dict(ROOFLINE_ABSTENTION),
            "dispatch_limitations": list(DISPATCH_LIMITATIONS),
            "comparators": comparators,
            "config": config,
            "host": host,
            "device": None,
            "sdpa_backends": None,
            "gpu_state_before": None,
            "gpu_state_after": None,
            "cases": [],
            "summary": {
                "cases_total": 0,
                "cases_passed": 0,
                "cases_failed": 0,
                "verdict_counts": {},
                "all_passed": False,
            },
        }
        rep["digest"] = record_digest("rek.mla_profile", rep, exclude="digest")
        return rep

    # Read GPU utilization before initializing the primary CUDA context to avoid
    # flagging our own context-creation burst (see docs/timing-v2.md section 1).
    gpu_before = _query_gpu_state()
    contamination = False
    if gpu_before.get("available"):
        try:
            contamination = float(gpu_before.get("utilization.gpu", 0.0)) > 10.0
        except (TypeError, ValueError):
            contamination = False

    dev = torch.device("cuda:0")
    props, (free_b, total_b) = torch.cuda.get_device_properties(0), torch.cuda.mem_get_info(0)

    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    cudnn_b = getattr(torch.backends, "cudnn", None)
    prev_cudnn_tf32 = bool(getattr(cudnn_b, "allow_tf32", False)) if cudnn_b is not None else None
    torch.backends.cuda.matmul.allow_tf32 = False
    if cudnn_b is not None and hasattr(cudnn_b, "allow_tf32"):
        cudnn_b.allow_tf32 = False

    cases: list[dict[str, Any]] = []
    try:
        for idx, (label, dims) in enumerate(selected_shapes):
            for m_idx, mode in enumerate(PROFILE_MODES):
                case_seed = seed + 1000 * idx + 100 * m_idx
                fx = make_profile_fixture(dims, case_seed, mode)
                gt = {k: torch.from_numpy(v).to(dev, non_blocking=False).contiguous() for k, v in fx["tensors"].items()}
                torch.cuda.synchronize()
                args = (
                    gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"],
                    gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"],
                )

                out_sdpa_before = run_sdpa_mla_cuda(*args)
                out_tri_before = md.run_triton_mla_cuda(*args)
                torch.cuda.synchronize()
                sdpa_np_before = out_sdpa_before.detach().cpu().numpy()
                tri_np_before = out_tri_before.detach().cpu().numpy()
                cmp_sdpa_before = compare(fx["ref_out"], sdpa_np_before, path="gpu")
                cmp_tri_before = compare(fx["ref_out"], tri_np_before, path="gpu")
                pre_ok = bool(cmp_sdpa_before["pass"] and cmp_tri_before["pass"])
                cross_diff = (
                    float(np.max(np.abs(tri_np_before.astype(np.float64) - sdpa_np_before.astype(np.float64))))
                    if tri_np_before.shape == sdpa_np_before.shape
                    else None
                )

                if pre_ok:
                    case_order_seed = _derive_seed(eff_order_seed, label, mode)
                    raw_pairs, eff_reps, timer_limited, method_dist = _run_paired_cuda_events(
                        torch,
                        lambda: run_sdpa_mla_cuda(*args),
                        lambda: md.run_triton_mla_cuda(*args),
                        n_pairs=pairs,
                        warmup=warmup,
                        target_block_ms=float(target_block_ms),
                        reps=reps,
                        order_seed=case_order_seed,
                    )
                    out_sdpa_after = run_sdpa_mla_cuda(*args)
                    out_tri_after = md.run_triton_mla_cuda(*args)
                    torch.cuda.synchronize()
                    cmp_sdpa_after = compare(fx["ref_out"], out_sdpa_after.detach().cpu().numpy(), path="gpu")
                    cmp_tri_after = compare(fx["ref_out"], out_tri_after.detach().cpu().numpy(), path="gpu")
                    post_ok = bool(cmp_sdpa_after["pass"] and cmp_tri_after["pass"])
                    case_ok = pre_ok and post_ok
                    paired = analyze_shape(
                        pairs=raw_pairs,
                        correctness_ok=case_ok,
                        contamination=contamination,
                        timer_limited=timer_limited,
                        required_pairs=pairs,
                        samples=bootstrap_samples,
                        seed=BOOTSTRAP_SEED ^ (case_order_seed & 0xFFFFFFFF),
                    )
                    timing_block: dict[str, Any] | None = {
                        "reps": eff_reps,
                        "n_pairs": pairs,
                        "order_seed": case_order_seed,
                        "timer_limited": timer_limited,
                        "contamination": contamination,
                        "distributions_us": method_dist,
                        "pairs": raw_pairs,
                    }
                    skip_reason = None
                    fail_diag = None if case_ok else {
                        "stage": "post_timing_validation",
                        "sdpa_pass": bool(cmp_sdpa_after["pass"]),
                        "sdpa_reason": cmp_sdpa_after.get("reason"),
                        "triton_pass": bool(cmp_tri_after["pass"]),
                        "triton_reason": cmp_tri_after.get("reason"),
                    }
                else:
                    cmp_sdpa_after = None
                    cmp_tri_after = None
                    case_ok = False
                    paired = None
                    timing_block = None
                    skip_reason = "pre_timing_validation_failed"
                    fail_diag = {
                        "stage": "pre_timing_validation",
                        "sdpa_pass": bool(cmp_sdpa_before["pass"]),
                        "sdpa_reason": cmp_sdpa_before.get("reason"),
                        "sdpa_max_norm_error": cmp_sdpa_before.get("max_norm_error"),
                        "triton_pass": bool(cmp_tri_before["pass"]),
                        "triton_reason": cmp_tri_before.get("reason"),
                        "triton_max_norm_error": cmp_tri_before.get("max_norm_error"),
                    }

                case_rec: dict[str, Any] = {
                    "name": f"{label}_{mode}",
                    "shape_label": label,
                    "mode": mode,
                    "dims": asdict(dims),
                    "row_offset": fx["row_offset"],
                    "query_tokens": fx["query_tokens"],
                    "fixture_digest": fx["fixture_digest"],
                    "estimated_logical_io_bytes": fx["estimated_logical_io_bytes"],
                    "verify_before": {
                        "baseline_sdpa": cmp_sdpa_before,
                        "candidate_triton": cmp_tri_before,
                        "cross_arm_max_abs_diff": cross_diff,
                    },
                    "verify_after": (
                        {"baseline_sdpa": cmp_sdpa_after, "candidate_triton": cmp_tri_after}
                        if cmp_sdpa_after is not None
                        else None
                    ),
                    "timing": timing_block,
                    "paired_analysis": paired,
                    "timing_skipped_reason": skip_reason,
                    "failure_diagnostics": fail_diag,
                    "passed": case_ok,
                }
                case_rec["case_digest"] = record_digest("rek.mla_profile.case", case_rec, exclude="case_digest")
                cases.append(case_rec)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        if cudnn_b is not None and prev_cudnn_tf32 is not None and hasattr(cudnn_b, "allow_tf32"):
            cudnn_b.allow_tf32 = prev_cudnn_tf32

    gpu_after = _query_gpu_state()
    n_passed = sum(1 for c in cases if c["passed"])
    verdict_counts: dict[str, int] = {}
    for c in cases:
        v = c["paired_analysis"]["verdict"] if c["paired_analysis"] is not None else "validation_failed"
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
    all_passed = bool(cases and n_passed == len(cases))

    rep = {
        "schema": SCHEMA,
        "status": "ok" if all_passed else "failed_verification",
        "reason": None if all_passed else "one_or_more_cases_failed_gpu_validation",
        "gpu_executed": True,
        "speed_claimed": False,
        "roofline_claimed": False,
        "roofline_abstention": dict(ROOFLINE_ABSTENTION),
        "dispatch_limitations": list(DISPATCH_LIMITATIONS),
        "comparators": comparators,
        "config": config,
        "host": host,
        "device": {
            "device_name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": int(props.total_memory),
            "free_memory_bytes": int(free_b),
            "reported_total_bytes": int(total_b),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda_runtime": torch.version.cuda,
            "fp32_matmul_tf32_disabled": True,
        },
        "sdpa_backends": _sdpa_backend_flags(torch),
        "gpu_state_before": gpu_before,
        "gpu_state_after": gpu_after,
        "cases": cases,
        "summary": {
            "cases_total": len(cases),
            "cases_passed": n_passed,
            "cases_failed": len(cases) - n_passed,
            "verdict_counts": verdict_counts,
            "all_passed": all_passed,
        },
    }
    rep["digest"] = record_digest("rek.mla_profile", rep, exclude="digest")
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rek.mla_profile",
        description="Opt-in paired CUDA profiling: PyTorch SDPA vs. Triton fused Gated MLA (FP32).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pairs", type=int, default=REQUIRED_PAIRS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--target-block-ms", type=float, default=5.0)
    parser.add_argument("--reps", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--shapes", choices=sorted(SHAPE_PRESETS), default="all")
    parser.add_argument("--order-seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run_profile_experiment(
            seed=args.seed,
            pairs=args.pairs,
            warmup=args.warmup,
            target_block_ms=args.target_block_ms,
            reps=args.reps,
            bootstrap_samples=args.bootstrap_samples,
            shapes=args.shapes,
            order_seed=args.order_seed,
        )
    except ContractError as exc:
        sys.stdout.write(json.dumps({"schema": SCHEMA, "status": "error", "error": str(exc)}, sort_keys=True, indent=2) + "\n")
        return EXIT_CONTRACT
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    if report["status"] == "blocked":
        return EXIT_BACKEND_UNAVAILABLE
    return EXIT_OK if report["status"] == "ok" else EXIT_VERIFY_FAILED


if __name__ == "__main__":
    raise SystemExit(main())

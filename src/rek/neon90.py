"""REK-90 first working research milestone: deterministic held-out prefill/decode gated MLA CPU suite,
explicit float64 reference, latent vs expanded float32 schedules, disjoint probe gate discovery,
bounded measured optimization search with CPU characterization, and fresh-shape evaluation comparing
a frozen standalone schedule against a REK-selected schedule using rek.contracts.compare and digests.

CLI: python -m rek.neon90 (writes a single JSON object with "cases" to stdout).
CPU NumPy only; no GPU or Etched accelerator access is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rek.contracts import (
    TOLERANCES,
    ContractError,
    canonical_json,
    compare,
    framed_digest,
    record_digest,
    sha256_hex,
)
from rek.evaluation.timing_stats import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, analyze_shape

SCHEMA = "rek.neon90/1"
EXPERIMENT = "rek-90-mla-cpu-milestone-1"
GATE_MODES = ("channel", "head", "none")
WORKLOAD_MODES = ("prefill", "decode")
THROUGHPUT_GATE_RATIO = 0.90
RATIO_FLOOR = 1e-3
CLASSIFY_EPS = 1e-6
STANDALONE_SCHEDULE = "frozen_standalone_latent_loop"
ABS_INPUT_BOUND = 4096.0
DEFAULT_SEED = 20261219


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def derive_seed(base_seed: int, *tags: object) -> int:
    if type(base_seed) is not int or base_seed < 0:
        raise ContractError("base_seed must be a non-negative int")
    h = hashlib.sha256()
    h.update(str(base_seed).encode("utf-8"))
    for tag in tags:
        s = str(tag).encode("utf-8")
        h.update(len(s).to_bytes(4, "big"))
        h.update(s)
    return int.from_bytes(h.digest()[:8], "big")


def array_digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return framed_digest(
        "rek.neon90.array",
        [str(a.dtype).encode("utf-8"), str(tuple(int(d) for d in a.shape)).encode("utf-8"), a.tobytes(order="C")],
    )


def weights_digest(weights: dict[str, np.ndarray]) -> str:
    parts: list[bytes] = []
    for key in sorted(weights):
        parts.append(key.encode("utf-8"))
        parts.append(array_digest(weights[key]).encode("utf-8"))
    return framed_digest("rek.neon90.weights", parts)


@dataclass(frozen=True)
class MlaWorkload:
    name: str
    mode: str
    gate_mode: str
    prefix_tokens: int
    query_tokens: int
    model: int
    heads: int
    latent: int
    content: int
    shared: int
    value: int

    def __post_init__(self) -> None:
        validate_workload(self)

    @property
    def total_tokens(self) -> int:
        return self.prefix_tokens + self.query_tokens

    @property
    def channels(self) -> int:
        return self.heads * self.value

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        d["channels"] = self.channels
        return d


def _require_pos_int(value: Any, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def validate_workload(w: Any) -> MlaWorkload:
    if not isinstance(w, MlaWorkload):
        raise ContractError("workload must be an MlaWorkload instance")
    if not isinstance(w.name, str) or not w.name.strip():
        raise ContractError("workload name must be a non-empty string")
    if w.mode not in WORKLOAD_MODES:
        raise ContractError(f"unsupported workload mode {w.mode!r}")
    if w.gate_mode not in GATE_MODES:
        raise ContractError(f"unsupported gate_mode {w.gate_mode!r}")
    _require_pos_int(w.prefix_tokens, "prefix_tokens", minimum=0)
    _require_pos_int(w.query_tokens, "query_tokens", minimum=1)
    if w.mode == "prefill" and w.prefix_tokens != 0:
        raise ContractError("prefill workload requires prefix_tokens == 0")
    if w.mode == "decode" and w.prefix_tokens < 1:
        raise ContractError("decode workload requires prefix_tokens >= 1")
    for field_name in ("model", "heads", "latent", "content", "shared", "value"):
        _require_pos_int(getattr(w, field_name), field_name, minimum=1)
    return w


def gate_columns(w: MlaWorkload) -> int:
    validate_workload(w)
    return {"channel": w.channels, "head": w.heads, "none": 0}[w.gate_mode]


def validate_matrix_2d(x: Any, rows: int, cols: int, name: str, dtype: np.dtype | type | None = None) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise ContractError(f"{name} must be a numpy ndarray")
    if x.ndim != 2:
        raise ContractError(f"{name} must be 2D, got ndim={x.ndim}")
    if x.shape != (rows, cols):
        raise ContractError(f"{name} shape mismatch: expected {(rows, cols)}, got {x.shape}")
    if dtype is not None and x.dtype != np.dtype(dtype):
        raise ContractError(f"{name} dtype mismatch: expected {np.dtype(dtype)}, got {x.dtype}")
    if not np.all(np.isfinite(x)):
        raise ContractError(f"{name} contains non-finite values")
    if x.size and float(np.max(np.abs(x))) > ABS_INPUT_BOUND:
        raise ContractError(f"{name} exceeds abs bound {ABS_INPUT_BOUND}")
    return x


def validate_weights(weights: Any, w: MlaWorkload) -> dict[str, np.ndarray]:
    validate_workload(w)
    if not isinstance(weights, dict):
        raise ContractError("weights must be a dict")
    expected_shapes = {
        "wq": (w.model, w.heads, w.content),
        "wqs": (w.model, w.heads, w.shared),
        "wdkv": (w.model, w.latent),
        "wks": (w.model, w.shared),
        "wuk": (w.heads, w.latent, w.content),
        "wuv": (w.heads, w.latent, w.value),
        "wg": (w.model, gate_columns(w)),
        "wo": (w.channels, w.model),
    }
    missing = set(expected_shapes) - set(weights)
    if missing:
        raise ContractError(f"missing weight keys: {sorted(missing)}")
    extra = set(weights) - set(expected_shapes)
    if extra:
        raise ContractError(f"unexpected weight keys: {sorted(extra)}")
    for k, shape in expected_shapes.items():
        arr = weights[k]
        if not isinstance(arr, np.ndarray):
            raise ContractError(f"weight {k!r} must be a numpy ndarray")
        if arr.shape != shape:
            raise ContractError(f"weight {k!r} shape mismatch: expected {shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ContractError(f"weight {k!r} contains non-finite values")
    return weights


def make_weights(w: MlaWorkload, seed: int) -> dict[str, np.ndarray]:
    validate_workload(w)
    rng = np.random.Generator(np.random.PCG64(seed))

    def draw(fan: int, *shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) / np.sqrt(float(fan))).astype(np.float64)

    return {
        "wq": draw(w.model, w.model, w.heads, w.content),
        "wqs": draw(w.model, w.model, w.heads, w.shared),
        "wdkv": draw(w.model, w.model, w.latent),
        "wks": draw(w.model, w.model, w.shared),
        "wuk": draw(w.latent, w.heads, w.latent, w.content),
        "wuv": draw(w.latent, w.heads, w.latent, w.value),
        "wg": draw(w.model, w.model, gate_columns(w)),
        "wo": draw(w.channels, w.channels, w.model),
    }


def make_sequence_input(w: MlaWorkload, seed: int) -> np.ndarray:
    validate_workload(w)
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.standard_normal((w.total_tokens, w.model)).astype(np.float32)
    return np.ascontiguousarray(x)


def cast_weights(weights: dict[str, np.ndarray], dtype: Any) -> dict[str, np.ndarray]:
    return {k: np.ascontiguousarray(np.asarray(v, dtype=dtype)) for k, v in weights.items()}


def public_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v for k, v in weights.items() if k != "wg"}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    neg = np.clip(-z, -80.0, 80.0)
    return np.asarray(1.0 / (1.0 + np.exp(neg)), dtype=z.dtype)


def _softmax(s: np.ndarray) -> np.ndarray:
    shifted = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def _causal_mask(query_tokens: int, total_tokens: int, prefix_tokens: int) -> np.ndarray:
    r = np.arange(query_tokens, dtype=np.int64)[:, None] + prefix_tokens
    c = np.arange(total_tokens, dtype=np.int64)[None, :]
    return c > r


def _gate_values_ref(x: np.ndarray, wg: np.ndarray | None, mode: str, w: MlaWorkload) -> np.ndarray:
    if mode == "none":
        return np.ones((x.shape[0], w.channels), dtype=x.dtype)
    if wg is None:
        raise ContractError(f"gate mode {mode!r} requires wg")
    g = _sigmoid(x @ wg)
    if mode == "channel":
        return g
    if mode == "head":
        return np.repeat(g, w.value, axis=1)
    raise ContractError(f"unknown gate mode {mode!r}")


def explicit_reference(
    x_full: np.ndarray,
    weights: dict[str, np.ndarray],
    w: MlaWorkload,
    gate_mode_override: str | None = None,
) -> dict[str, np.ndarray]:
    """Explicit float64 K/V causal attention reference over full sequence, returning query-slice outputs."""
    validate_workload(w)
    mode = gate_mode_override if gate_mode_override is not None else w.gate_mode
    if mode not in GATE_MODES:
        raise ContractError(f"unsupported gate mode {mode!r}")
    if gate_mode_override is None:
        validate_weights(weights, w)
    x = validate_matrix_2d(x_full, w.total_tokens, w.model, "x_full").astype(np.float64)
    wf = cast_weights(weights, np.float64)

    q = np.einsum("td,dhc->thc", x, wf["wq"])
    qs = np.einsum("td,dhs->ths", x, wf["wqs"])
    c = x @ wf["wdkv"]
    ks = x @ wf["wks"]
    scale = 1.0 / math.sqrt(float(w.content + w.shared))
    mask = _causal_mask(w.query_tokens, w.total_tokens, w.prefix_tokens)

    q_slice = q[w.prefix_tokens :]
    qs_slice = qs[w.prefix_tokens :]
    x_slice = x[w.prefix_tokens :]

    heads = []
    for h in range(w.heads):
        k = c @ wf["wuk"][h]
        v = c @ wf["wuv"][h]
        scores = (q_slice[:, h] @ k.T + qs_slice[:, h] @ ks.T) * scale
        masked = np.where(mask, -np.inf, scores)
        probs = _softmax(masked)
        heads.append(probs @ v)
    attn = np.concatenate(heads, axis=1)
    gated = attn * _gate_values_ref(x_slice, wf.get("wg"), mode, w)
    out = gated @ wf["wo"]
    return {"attn": attn, "gated": gated, "out": out}


@dataclass(frozen=True)
class PreparedInput:
    """Validated float32 runtime input bundle for a workload."""
    x_query: np.ndarray
    c_prefix: np.ndarray
    ks_prefix: np.ndarray
    x_full_digest: str
    input_digest: str


def build_runtime_input(x_full: np.ndarray, weights_f32: dict[str, np.ndarray], w: MlaWorkload) -> PreparedInput:
    validate_workload(w)
    x32 = np.ascontiguousarray(validate_matrix_2d(x_full, w.total_tokens, w.model, "x_full").astype(np.float32))
    x_query = np.ascontiguousarray(x32[w.prefix_tokens :])
    if w.prefix_tokens > 0:
        x_pre = x32[: w.prefix_tokens]
        c_prefix = np.ascontiguousarray(x_pre @ weights_f32["wdkv"])
        ks_prefix = np.ascontiguousarray(x_pre @ weights_f32["wks"])
    else:
        c_prefix = np.empty((0, w.latent), dtype=np.float32)
        ks_prefix = np.empty((0, w.shared), dtype=np.float32)
    full_d = array_digest(x32)
    in_d = framed_digest(
        "rek.neon90.runtime_input",
        [array_digest(x_query).encode(), array_digest(c_prefix).encode(), array_digest(ks_prefix).encode()],
    )
    return PreparedInput(x_query=x_query, c_prefix=c_prefix, ks_prefix=ks_prefix, x_full_digest=full_d, input_digest=in_d)


def validate_runtime_input(inp: PreparedInput, w: MlaWorkload) -> None:
    if not isinstance(inp, PreparedInput):
        raise ContractError("runtime input must be PreparedInput")
    validate_matrix_2d(inp.x_query, w.query_tokens, w.model, "x_query", dtype=np.float32)
    validate_matrix_2d(inp.c_prefix, w.prefix_tokens, w.latent, "c_prefix", dtype=np.float32)
    validate_matrix_2d(inp.ks_prefix, w.prefix_tokens, w.shared, "ks_prefix", dtype=np.float32)


# ---------------------------------------------------------------------------
# Schedule implementations (latent vs expanded float32 + frozen standalone + controls)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScheduleSpec:
    name: str
    family: str           # "latent", "expanded", or "negative_control"
    is_negative_control: bool
    description: str


CANDIDATE_SCHEDULES: tuple[ScheduleSpec, ...] = (
    ScheduleSpec(
        name=STANDALONE_SCHEDULE,
        family="latent",
        is_negative_control=False,
        description="Frozen standalone mla_probe-style absorbed latent schedule with einsum projections and per-head Python loop.",
    ),
    ScheduleSpec(
        name="latent_batched_3d",
        family="latent",
        is_negative_control=False,
        description="Vectorized absorbed latent schedule using 2D matmul projections and 3D batched head matmuls.",
    ),
    ScheduleSpec(
        name="latent_fused_2d_gemm",
        family="latent",
        is_negative_control=False,
        description="Absorbed latent schedule with fused input projection SGEMM and flattened 2D SGEMM score/value contractions.",
    ),
    ScheduleSpec(
        name="expanded_loop",
        family="expanded",
        is_negative_control=False,
        description="Expanded K/V float32 schedule materializing per-head K and V inside a Python head loop.",
    ),
    ScheduleSpec(
        name="expanded_fused_batched",
        family="expanded",
        is_negative_control=False,
        description="Expanded K/V float32 schedule with fused input projection, single-SGEMM KV expansion, and 3D batched attention.",
    ),
    ScheduleSpec(
        name="expanded_blocked_causal_64",
        family="expanded",
        is_negative_control=False,
        description="Expanded K/V float32 schedule with fused projections, single-SGEMM KV expansion, and 64-token query-blocked causal attention.",
    ),
    ScheduleSpec(
        name="expanded_blocked_causal_32",
        family="expanded",
        is_negative_control=False,
        description="Expanded K/V float32 schedule with fused projections, single-SGEMM KV expansion, and 32-token query-blocked causal attention.",
    ),
    ScheduleSpec(
        name="control_wrong_shared_key_dropped",
        family="negative_control",
        is_negative_control=True,
        description="Deliberately wrong negative control omitting the shared unrotated NoPE key term (faster FLOPs, mathematically wrong).",
    ),
    ScheduleSpec(
        name="control_wrong_causal_shift",
        family="negative_control",
        is_negative_control=True,
        description="Deliberately wrong negative control with +1 shifted causal/cache window (leaks future or drops current context).",
    ),
)

SCHEDULE_MAP: dict[str, ScheduleSpec] = {s.name: s for s in CANDIDATE_SCHEDULES}


def _apply_gate_f32(o: np.ndarray, gate_logits: np.ndarray | None, mode: str, w: MlaWorkload) -> np.ndarray:
    if mode == "none":
        return o
    assert gate_logits is not None
    g = _sigmoid(gate_logits)
    if mode == "channel":
        return o * g
    if mode == "head":
        return (o.reshape(w.query_tokens, w.heads, w.value) * g[:, :, None]).reshape(w.query_tokens, w.channels)
    raise ContractError(f"unknown gate mode {mode!r}")


def _pack_fused_input_weight(w32: dict[str, np.ndarray], w: MlaWorkload) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    parts = [
        w32["wq"].reshape(w.model, w.heads * w.content),
        w32["wqs"].reshape(w.model, w.heads * w.shared),
        w32["wdkv"],
        w32["wks"],
    ]
    o1 = w.heads * w.content
    o2 = o1 + w.heads * w.shared
    o3 = o2 + w.latent
    o4 = o3 + w.shared
    if w.gate_mode != "none":
        parts.append(w32["wg"])
    w_in = np.ascontiguousarray(np.concatenate(parts, axis=1))
    return w_in, (o1, o2, o3, o4)


def _concat_cache(prefix: np.ndarray, new: np.ndarray, prefix_tokens: int) -> np.ndarray:
    if prefix_tokens == 0:
        return new
    out = np.empty((prefix_tokens + new.shape[0], new.shape[1]), dtype=np.float32)
    out[:prefix_tokens] = prefix
    out[prefix_tokens:] = new
    return out


def prepare_schedule(
    schedule_name: str,
    weights_f32: dict[str, np.ndarray],
    w: MlaWorkload,
) -> tuple[Callable[[PreparedInput], np.ndarray], float]:
    """Prepare a pure float32 schedule callable for workload w, returning (fn, prepare_ms)."""
    validate_workload(w)
    if schedule_name not in SCHEDULE_MAP:
        raise ContractError(f"unknown schedule {schedule_name!r}")
    t0 = time.perf_counter()

    scale = np.float32(1.0 / math.sqrt(float(w.content + w.shared)))
    mask = _causal_mask(w.query_tokens, w.total_tokens, w.prefix_tokens)
    has_mask = bool(np.any(mask))
    neg_inf = np.float32(-np.inf)
    wo = np.ascontiguousarray(weights_f32["wo"])
    wq = weights_f32["wq"]
    wqs = weights_f32["wqs"]
    wdkv = weights_f32["wdkv"]
    wks = weights_f32["wks"]
    wuk = weights_f32["wuk"]
    wuv = weights_f32["wuv"]
    wg = weights_f32["wg"]

    if schedule_name == STANDALONE_SCHEDULE:
        def run_standalone(inp: PreparedInput) -> np.ndarray:
            xq = inp.x_query
            q = np.einsum("td,dhc->thc", xq, wq)
            qs = np.einsum("td,dhs->ths", xq, wqs)
            c = _concat_cache(inp.c_prefix, xq @ wdkv, w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, xq @ wks, w.prefix_tokens)
            head_outs = []
            for h in range(w.heads):
                q_lat = q[:, h] @ wuk[h].T
                s = (q_lat @ c.T + qs[:, h] @ ks.T) * scale
                if has_mask:
                    s = np.where(mask, neg_inf, s)
                p = _softmax(s)
                head_outs.append((p @ c) @ wuv[h])
            o = np.concatenate(head_outs, axis=1)
            gate_logits = None if w.gate_mode == "none" else (xq @ wg)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_standalone

    elif schedule_name == "latent_batched_3d":
        wq_2d = np.ascontiguousarray(wq.reshape(w.model, w.heads * w.content))
        wqs_2d = np.ascontiguousarray(wqs.reshape(w.model, w.heads * w.shared))
        wuk_t = np.ascontiguousarray(np.swapaxes(wuk, 1, 2))  # (H, dc, L)
        wuv_c = np.ascontiguousarray(wuv)  # (H, L, dv)

        def run_latent_batched_3d(inp: PreparedInput) -> np.ndarray:
            xq = inp.x_query
            q = (xq @ wq_2d).reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            qs = (xq @ wqs_2d).reshape(w.query_tokens, w.heads, w.shared).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, xq @ wdkv, w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, xq @ wks, w.prefix_tokens)
            q_lat = np.matmul(q, wuk_t)  # (H, Q, L)
            s = (np.matmul(q_lat, c.T) + np.matmul(qs, ks.T)) * scale
            if has_mask:
                s[:, mask] = neg_inf
            p = _softmax(s)
            o_lat = np.matmul(p, c)
            o = np.matmul(o_lat, wuv_c).transpose(1, 0, 2).reshape(w.query_tokens, w.channels)
            gate_logits = None if w.gate_mode == "none" else (xq @ wg)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_latent_batched_3d

    elif schedule_name == "latent_fused_2d_gemm":
        w_in, (o1, o2, o3, o4) = _pack_fused_input_weight(weights_f32, w)
        wuk_t = np.ascontiguousarray(np.swapaxes(wuk, 1, 2))  # (H, dc, L)
        wuv_c = np.ascontiguousarray(wuv)  # (H, L, dv)
        hq = w.heads * w.query_tokens

        def run_latent_fused(inp: PreparedInput) -> np.ndarray:
            proj = inp.x_query @ w_in
            q = proj[:, :o1].reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            qs = proj[:, o1:o2].reshape(w.query_tokens, w.heads, w.shared).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, proj[:, o2:o3], w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, proj[:, o3:o4], w.prefix_tokens)
            gate_logits = None if w.gate_mode == "none" else proj[:, o4:]

            q_lat = np.matmul(q, wuk_t)  # (H, Q, L)
            s2d = q_lat.reshape(hq, w.latent) @ c.T
            s2d += qs.reshape(hq, w.shared) @ ks.T
            s = s2d.reshape(w.heads, w.query_tokens, w.total_tokens)
            s *= scale
            if has_mask:
                s[:, mask] = neg_inf
            p = _softmax(s)
            o_lat = (p.reshape(hq, w.total_tokens) @ c).reshape(w.heads, w.query_tokens, w.latent)
            o = np.matmul(o_lat, wuv_c).transpose(1, 0, 2).reshape(w.query_tokens, w.channels)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_latent_fused

    elif schedule_name == "expanded_loop":
        def run_expanded_loop(inp: PreparedInput) -> np.ndarray:
            xq = inp.x_query
            q = np.einsum("td,dhc->thc", xq, wq)
            qs = np.einsum("td,dhs->ths", xq, wqs)
            c = _concat_cache(inp.c_prefix, xq @ wdkv, w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, xq @ wks, w.prefix_tokens)
            head_outs = []
            for h in range(w.heads):
                k = c @ wuk[h]
                v = c @ wuv[h]
                s = (q[:, h] @ k.T + qs[:, h] @ ks.T) * scale
                if has_mask:
                    s = np.where(mask, neg_inf, s)
                p = _softmax(s)
                head_outs.append(p @ v)
            o = np.concatenate(head_outs, axis=1)
            gate_logits = None if w.gate_mode == "none" else (xq @ wg)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_expanded_loop

    elif schedule_name == "expanded_fused_batched":
        w_in, (o1, o2, o3, o4) = _pack_fused_input_weight(weights_f32, w)
        w_kv_exp = np.ascontiguousarray(
            np.concatenate(
                [
                    wuk.transpose(1, 0, 2).reshape(w.latent, w.heads * w.content),
                    wuv.transpose(1, 0, 2).reshape(w.latent, w.heads * w.value),
                ],
                axis=1,
            )
        )
        k_cols = w.heads * w.content
        hq = w.heads * w.query_tokens

        def run_expanded_fused(inp: PreparedInput) -> np.ndarray:
            proj = inp.x_query @ w_in
            q = proj[:, :o1].reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            qs = proj[:, o1:o2].reshape(w.query_tokens, w.heads, w.shared).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, proj[:, o2:o3], w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, proj[:, o3:o4], w.prefix_tokens)
            gate_logits = None if w.gate_mode == "none" else proj[:, o4:]

            kv = c @ w_kv_exp
            k = kv[:, :k_cols].reshape(w.total_tokens, w.heads, w.content).transpose(1, 2, 0)  # (H, dc, S)
            v = kv[:, k_cols:].reshape(w.total_tokens, w.heads, w.value).transpose(1, 0, 2)  # (H, S, dv)
            s = np.matmul(q, k)
            s += (qs.reshape(hq, w.shared) @ ks.T).reshape(w.heads, w.query_tokens, w.total_tokens)
            s *= scale
            if has_mask:
                s[:, mask] = neg_inf
            p = _softmax(s)
            o = np.matmul(p, v).transpose(1, 0, 2).reshape(w.query_tokens, w.channels)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_expanded_fused

    elif schedule_name in ("expanded_blocked_causal_64", "expanded_blocked_causal_32"):
        block_q = 64 if schedule_name.endswith("_64") else 32
        w_in, (o1, o2, o3, o4) = _pack_fused_input_weight(weights_f32, w)
        w_kv_exp = np.ascontiguousarray(
            np.concatenate(
                [
                    wuk.transpose(1, 0, 2).reshape(w.latent, w.heads * w.content),
                    wuv.transpose(1, 0, 2).reshape(w.latent, w.heads * w.value),
                ],
                axis=1,
            )
        )
        k_cols = w.heads * w.content
        block_specs: list[tuple[int, int, int, np.ndarray | None]] = []
        for q0 in range(0, w.query_tokens, block_q):
            q1 = min(q0 + block_q, w.query_tokens)
            kend = w.prefix_tokens + q1
            bm = mask[q0:q1, :kend]
            block_specs.append((q0, q1, kend, bm if bool(np.any(bm)) else None))

        def run_expanded_blocked(inp: PreparedInput) -> np.ndarray:
            proj = inp.x_query @ w_in
            q = proj[:, :o1].reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            qs = proj[:, o1:o2].reshape(w.query_tokens, w.heads, w.shared).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, proj[:, o2:o3], w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, proj[:, o3:o4], w.prefix_tokens)
            gate_logits = None if w.gate_mode == "none" else proj[:, o4:]

            kv = c @ w_kv_exp
            k = kv[:, :k_cols].reshape(w.total_tokens, w.heads, w.content).transpose(1, 2, 0)
            v = kv[:, k_cols:].reshape(w.total_tokens, w.heads, w.value).transpose(1, 0, 2)
            out_h = np.empty((w.query_tokens, w.channels), dtype=np.float32)
            for q0, q1, kend, bm in block_specs:
                qb = q[:, q0:q1, :]
                qsb = qs[:, q0:q1, :]
                sb = np.matmul(qb, k[:, :, :kend])
                sb += (qsb.reshape(w.heads * (q1 - q0), w.shared) @ ks[:kend].T).reshape(w.heads, q1 - q0, kend)
                sb *= scale
                if bm is not None:
                    sb[:, bm] = neg_inf
                pb = _softmax(sb)
                out_h[q0:q1] = np.matmul(pb, v[:, :kend, :]).transpose(1, 0, 2).reshape(q1 - q0, w.channels)
            gated = _apply_gate_f32(out_h, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_expanded_blocked

    elif schedule_name == "control_wrong_shared_key_dropped":
        w_in, (o1, o2, o3, o4) = _pack_fused_input_weight(weights_f32, w)
        wuk_t = np.ascontiguousarray(np.swapaxes(wuk, 1, 2))
        wuv_c = np.ascontiguousarray(wuv)
        hq = w.heads * w.query_tokens

        def run_wrong_dropped_shared(inp: PreparedInput) -> np.ndarray:
            proj = inp.x_query @ w_in
            q = proj[:, :o1].reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, proj[:, o2:o3], w.prefix_tokens)
            gate_logits = None if w.gate_mode == "none" else proj[:, o4:]
            q_lat = np.matmul(q, wuk_t)
            # Deliberate bug: drops the shared unrotated NoPE key score term qs @ ks.T
            s = (q_lat.reshape(hq, w.latent) @ c.T).reshape(w.heads, w.query_tokens, w.total_tokens) * scale
            if has_mask:
                s[:, mask] = neg_inf
            p = _softmax(s)
            o_lat = (p.reshape(hq, w.total_tokens) @ c).reshape(w.heads, w.query_tokens, w.latent)
            o = np.matmul(o_lat, wuv_c).transpose(1, 0, 2).reshape(w.query_tokens, w.channels)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_wrong_dropped_shared

    elif schedule_name == "control_wrong_causal_shift":
        w_in, (o1, o2, o3, o4) = _pack_fused_input_weight(weights_f32, w)
        wuk_t = np.ascontiguousarray(np.swapaxes(wuk, 1, 2))
        wuv_c = np.ascontiguousarray(wuv)
        hq = w.heads * w.query_tokens
        # Deliberate bug: in prefill leaks +1 future token; in decode omits the last token from cache
        shifted_mask = _causal_mask(w.query_tokens, w.total_tokens, w.prefix_tokens + 1)

        def run_wrong_shift(inp: PreparedInput) -> np.ndarray:
            proj = inp.x_query @ w_in
            q = proj[:, :o1].reshape(w.query_tokens, w.heads, w.content).transpose(1, 0, 2)
            qs = proj[:, o1:o2].reshape(w.query_tokens, w.heads, w.shared).transpose(1, 0, 2)
            c = _concat_cache(inp.c_prefix, proj[:, o2:o3], w.prefix_tokens)
            ks = _concat_cache(inp.ks_prefix, proj[:, o3:o4], w.prefix_tokens)
            gate_logits = None if w.gate_mode == "none" else proj[:, o4:]
            q_lat = np.matmul(q, wuk_t)
            if w.mode == "decode":
                # Deliberate cache-index shift: drops the latest token from KV attendance
                end = max(1, w.total_tokens - 1)
                s = (
                    q_lat.reshape(hq, w.latent) @ c[:end].T + qs.reshape(hq, w.shared) @ ks[:end].T
                ).reshape(w.heads, w.query_tokens, end) * scale
                p = _softmax(s)
                o_lat = (p.reshape(hq, end) @ c[:end]).reshape(w.heads, w.query_tokens, w.latent)
            else:
                s = (
                    q_lat.reshape(hq, w.latent) @ c.T + qs.reshape(hq, w.shared) @ ks.T
                ).reshape(w.heads, w.query_tokens, w.total_tokens) * scale
                if bool(np.any(shifted_mask)):
                    s[:, shifted_mask] = neg_inf
                p = _softmax(s)
                o_lat = (p.reshape(hq, w.total_tokens) @ c).reshape(w.heads, w.query_tokens, w.latent)
            o = np.matmul(o_lat, wuv_c).transpose(1, 0, 2).reshape(w.query_tokens, w.channels)
            gated = _apply_gate_f32(o, gate_logits, w.gate_mode, w)
            return np.ascontiguousarray(gated @ wo)
        fn = run_wrong_shift

    else:
        raise ContractError(f"unhandled schedule {schedule_name!r}")

    prepare_ms = (time.perf_counter() - t0) * 1e3
    return fn, float(prepare_ms)


# ---------------------------------------------------------------------------
# CPU & workload characterization
# ---------------------------------------------------------------------------

def characterize_cpu(seed: int) -> dict[str, Any]:
    """Capture host CPU metadata and run deterministic float32 GEMM/memory microbenchmarks."""
    rng = np.random.Generator(np.random.PCG64(derive_seed(seed, "cpu_characterize")))
    n = 256
    a = np.ascontiguousarray(rng.standard_normal((n, n)).astype(np.float32))
    b = np.ascontiguousarray(rng.standard_normal((n, n)).astype(np.float32))
    for _ in range(5):
        _ = a @ b
    gemm_times = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = a @ b
        gemm_times.append(time.perf_counter() - t0)
    gemm_med_s = float(np.median(gemm_times))
    gemm_gflops = float((2.0 * n * n * n) / max(gemm_med_s, 1e-12) / 1e9)

    buf_n = 1_000_000
    src = np.ascontiguousarray(rng.standard_normal(buf_n).astype(np.float32))
    dst = np.empty_like(src)
    for _ in range(3):
        np.copyto(dst, src)
    copy_times = []
    for _ in range(15):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        copy_times.append(time.perf_counter() - t0)
    copy_med_s = float(np.median(copy_times))
    mem_gb_s = float((2.0 * buf_n * 4.0) / max(copy_med_s, 1e-12) / 1e9)

    clock_info = time.get_clock_info("perf_counter")
    thread_env = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    return {
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "perf_counter_resolution_ns": float(clock_info.resolution * 1e9),
        "thread_env": thread_env,
        "microbench": {
            "sgemm_256_median_us": gemm_med_s * 1e6,
            "sgemm_256_gflops": gemm_gflops,
            "memcpy_4mb_median_us": copy_med_s * 1e6,
            "memcpy_4mb_gb_s": mem_gb_s,
            "ridge_point_flops_per_byte": gemm_gflops / max(mem_gb_s, 1e-9),
        },
        "accelerator_access": {
            "gpu_available": False,
            "etched_available": False,
            "execution_device": "cpu_numpy",
        },
    }


def characterize_workload(w: MlaWorkload) -> dict[str, Any]:
    """Analytical FLOP and working-set characterization distinguishing prefill vs decode schedules."""
    validate_workload(w)
    q_tok = w.query_tokens
    s_tok = w.total_tokens
    h = w.heads
    L = w.latent
    dc = w.content
    ds = w.shared
    dv = w.value
    d = w.model
    gcols = gate_columns(w)

    # Shared projections + output projection FLOPs (2 * M * K * N)
    proj_flops = 2 * q_tok * d * (h * dc + h * ds + L + ds + gcols) + 2 * q_tok * (h * dv) * d
    shared_score_flops = 2 * h * q_tok * s_tok * ds

    # Latent (absorbed) attention FLOPs: q_lat + q_lat@C^T + P@C + o_lat@Wuv
    latent_attn_flops = (
        2 * h * q_tok * dc * L
        + 2 * h * q_tok * s_tok * L
        + 2 * h * q_tok * s_tok * L
        + 2 * h * q_tok * L * dv
    )
    # Expanded K/V attention FLOPs: C@Wuk + C@Wuv + Q@K^T + P@V
    expanded_attn_flops = (
        2 * h * s_tok * L * dc
        + 2 * h * s_tok * L * dv
        + 2 * h * q_tok * s_tok * dc
        + 2 * h * q_tok * s_tok * dv
    )
    # Causal blocked expanded roughly halves quadratic score & PV terms when prefix == 0
    causal_frac = 0.5 * (1.0 + 1.0 / max(q_tok, 1)) if w.prefix_tokens == 0 else (w.prefix_tokens + 0.5 * q_tok) / s_tok
    expanded_blocked_attn_flops = (
        2 * h * s_tok * L * (dc + dv)
        + causal_frac * (2 * h * q_tok * s_tok * (dc + dv))
    )

    total_latent = float(proj_flops + shared_score_flops + latent_attn_flops)
    total_expanded = float(proj_flops + shared_score_flops + expanded_attn_flops)
    total_expanded_blocked = float(proj_flops + shared_score_flops + expanded_blocked_attn_flops)

    latent_cache_bytes = int(4 * s_tok * (L + ds))
    expanded_kv_bytes = int(4 * s_tok * h * (dc + dv))
    return {
        "mode": w.mode,
        "query_to_seq_ratio": float(q_tok / s_tok),
        "latent_over_head_kv_dim": float((2.0 * L) / (dc + dv)),
        "estimated_flops": {
            "latent": total_latent,
            "expanded": total_expanded,
            "expanded_blocked_causal": total_expanded_blocked,
        },
        "flop_ratio_latent_over_expanded": float(total_latent / max(total_expanded, 1.0)),
        "logical_kv_bytes": {
            "compressed_latent_cache": latent_cache_bytes,
            "materialized_expanded_kv": expanded_kv_bytes,
            "compression_ratio": float(expanded_kv_bytes / max(latent_cache_bytes, 1)),
        },
    }


# ---------------------------------------------------------------------------
# Correctness validation using actual rek.contracts.compare
# ---------------------------------------------------------------------------

def validate_schedule_output(
    fn: Callable[[PreparedInput], np.ndarray],
    inp: PreparedInput,
    ref64: np.ndarray,
    w: MlaWorkload,
) -> dict[str, Any]:
    """Run schedule once on validated input, verify no input mutation, and compare via rek.contracts.compare."""
    validate_runtime_input(inp, w)
    before_digests = (array_digest(inp.x_query), array_digest(inp.c_prefix), array_digest(inp.ks_prefix))
    t0 = time.perf_counter()
    try:
        actual = fn(inp)
    except Exception as exc:
        return {
            "pass": False,
            "reason": "runtime_error",
            "error": f"{type(exc).__name__}: {exc}",
            "input_unchanged": True,
            "elapsed_ms": (time.perf_counter() - t0) * 1e3,
        }
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    after_digests = (array_digest(inp.x_query), array_digest(inp.c_prefix), array_digest(inp.ks_prefix))
    input_unchanged = before_digests == after_digests
    cmp_res = compare(ref64, actual, path="cpu")
    passed = bool(cmp_res["pass"] and input_unchanged)
    if not input_unchanged and cmp_res["pass"]:
        cmp_res = {**cmp_res, "pass": False, "reason": "input_mutated"}
    out_digest = array_digest(actual) if isinstance(actual, np.ndarray) else None
    return {
        **cmp_res,
        "pass": passed,
        "input_unchanged": input_unchanged,
        "output_digest": out_digest,
        "elapsed_ms": float(elapsed_ms),
    }


# ---------------------------------------------------------------------------
# Randomized paired warm timing harness (with median, variance, and analyze_shape)
# ---------------------------------------------------------------------------

def _calibrate_reps(
    fn_a: Callable[[PreparedInput], np.ndarray],
    fn_b: Callable[[PreparedInput], np.ndarray],
    inp: PreparedInput,
    target_block_ms: float,
    max_reps: int = 2000,
) -> tuple[int, bool]:
    """Choose equal repetition count targeting >= target_block_ms for the faster method."""
    t_a0 = time.perf_counter()
    fn_a(inp)
    dt_a = time.perf_counter() - t_a0
    t_b0 = time.perf_counter()
    fn_b(inp)
    dt_b = time.perf_counter() - t_b0
    faster_s = max(min(dt_a, dt_b), 1e-7)
    reps = int(math.ceil((target_block_ms / 1000.0) / faster_s))
    reps = max(1, min(reps, max_reps))
    # Verify calibrated block duration
    t0 = time.perf_counter()
    for _ in range(reps):
        fn_b(inp)
    actual_ms = (time.perf_counter() - t0) * 1000.0
    if actual_ms < target_block_ms * 0.5 and reps < max_reps:
        scale = int(math.ceil(target_block_ms / max(actual_ms, 1e-4)))
        reps = min(max_reps, max(reps + 1, reps * scale))
    clock_res_ms = time.get_clock_info("perf_counter").resolution * 1000.0
    timer_limited = actual_ms < max(0.15, 1000.0 * clock_res_ms)
    return reps, timer_limited


def _sample_stats_us(values_us: list[float]) -> dict[str, float]:
    arr = np.asarray(values_us, dtype=np.float64)
    med = float(np.median(arr))
    var = float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0
    std = float(math.sqrt(var))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    p10, p90 = np.percentile(arr, [10.0, 90.0])
    return {
        "n_blocks": int(arr.size),
        "median_us": med,
        "mean_us": float(np.mean(arr)),
        "variance_us2": var,
        "std_us": std,
        "cv": float(std / max(med, 1e-12)),
        "iqr_us": float(q75 - q25),
        "p10_us": float(p10),
        "p90_us": float(p90),
        "min_us": float(np.min(arr)),
        "max_us": float(np.max(arr)),
    }


def run_paired_timing(
    baseline_fn: Callable[[PreparedInput], np.ndarray],
    candidate_fn: Callable[[PreparedInput], np.ndarray],
    timing_inp: PreparedInput,
    ref64_timing: np.ndarray,
    w: MlaWorkload,
    n_pairs: int,
    warmup: int,
    target_block_ms: float,
    seed: int,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Run balanced randomized AB/BA paired warm timing blocks with pre/post correctness checks."""
    if n_pairs < 2 or n_pairs % 2 != 0:
        raise ContractError("n_pairs must be an even int >= 2")
    if warmup < 0:
        raise ContractError("warmup must be >= 0")

    verify_before = {
        "baseline": validate_schedule_output(baseline_fn, timing_inp, ref64_timing, w),
        "candidate": validate_schedule_output(candidate_fn, timing_inp, ref64_timing, w),
    }
    for _ in range(warmup):
        baseline_fn(timing_inp)
        candidate_fn(timing_inp)

    reps, timer_limited = _calibrate_reps(baseline_fn, candidate_fn, timing_inp, target_block_ms)

    rng = np.random.Generator(np.random.PCG64(seed))
    orders = ["AB"] * (n_pairs // 2) + ["BA"] * (n_pairs // 2)
    rng.shuffle(orders)

    pairs: list[dict[str, Any]] = []
    base_us_samples: list[float] = []
    cand_us_samples: list[float] = []

    for idx, order in enumerate(orders):
        if order == "AB":
            t0 = time.perf_counter()
            for _ in range(reps):
                baseline_fn(timing_inp)
            b_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            for _ in range(reps):
                candidate_fn(timing_inp)
            c_ms = (time.perf_counter() - t1) * 1000.0
        else:
            t1 = time.perf_counter()
            for _ in range(reps):
                candidate_fn(timing_inp)
            c_ms = (time.perf_counter() - t1) * 1000.0

            t0 = time.perf_counter()
            for _ in range(reps):
                baseline_fn(timing_inp)
            b_ms = (time.perf_counter() - t0) * 1000.0

        b_us = (1000.0 * b_ms) / reps
        c_us = (1000.0 * c_ms) / reps
        base_us_samples.append(b_us)
        cand_us_samples.append(c_us)
        pairs.append({
            "pair_index": idx,
            "order": order,
            "reps": reps,
            "baseline_ms": float(b_ms),
            "candidate_ms": float(c_ms),
            "ratio_base_over_cand": float(b_us / max(c_us, 1e-12)),
        })

    verify_after = {
        "baseline": validate_schedule_output(baseline_fn, timing_inp, ref64_timing, w),
        "candidate": validate_schedule_output(candidate_fn, timing_inp, ref64_timing, w),
    }
    timing_correctness_ok = bool(
        verify_before["baseline"]["pass"]
        and verify_before["candidate"]["pass"]
        and verify_after["baseline"]["pass"]
        and verify_after["candidate"]["pass"]
    )
    stats = analyze_shape(
        pairs=pairs,
        correctness_ok=timing_correctness_ok,
        contamination=False,
        timer_limited=timer_limited,
        required_pairs=n_pairs,
        samples=bootstrap_samples,
        seed=BOOTSTRAP_SEED ^ (seed & 0xFFFFFFFF),
    )
    base_stats = _sample_stats_us(base_us_samples)
    cand_stats = _sample_stats_us(cand_us_samples)
    cand_calls_per_s = float(1e6 / max(cand_stats["median_us"], 1e-12))
    base_calls_per_s = float(1e6 / max(base_stats["median_us"], 1e-12))
    return {
        "reps": reps,
        "warmup": warmup,
        "n_pairs": n_pairs,
        "timer_limited": timer_limited,
        "timing_correctness_ok": timing_correctness_ok,
        "verify_before": {
            "baseline_pass": verify_before["baseline"]["pass"],
            "candidate_pass": verify_before["candidate"]["pass"],
            "candidate_max_norm_error": verify_before["candidate"].get("max_norm_error"),
        },
        "verify_after": {
            "baseline_pass": verify_after["baseline"]["pass"],
            "candidate_pass": verify_after["candidate"]["pass"],
            "candidate_max_norm_error": verify_after["candidate"].get("max_norm_error"),
        },
        "baseline_stats": {
            **base_stats,
            "throughput_calls_per_s": base_calls_per_s,
            "throughput_query_tokens_per_s": base_calls_per_s * w.query_tokens,
        },
        "candidate_stats": {
            **cand_stats,
            "throughput_calls_per_s": cand_calls_per_s,
            "throughput_query_tokens_per_s": cand_calls_per_s * w.query_tokens,
        },
        "paired_analysis": stats,
        "pair_ratios_summary": {
            "median": float(np.median([p["ratio_base_over_cand"] for p in pairs])),
            "variance": float(np.var([p["ratio_base_over_cand"] for p in pairs], ddof=1)),
            "min": float(min(p["ratio_base_over_cand"] for p in pairs)),
            "max": float(max(p["ratio_base_over_cand"] for p in pairs)),
        },
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Disjoint probe gate discovery with declared visibility & anti-leakage auditing
# ---------------------------------------------------------------------------

class GateOracle:
    """Opaque gate black-box oracle with query logging and strict hidden-weight encapsulation."""

    def __init__(self, weights: dict[str, np.ndarray], w: MlaWorkload) -> None:
        validate_workload(w)
        validate_weights(weights, w)
        self._hidden_weights = {k: v.copy() for k, v in weights.items()}
        self._workload = w
        self._queries: list[str] = []

    def query(self, x: np.ndarray) -> np.ndarray:
        x_val = validate_matrix_2d(x, self._workload.total_tokens, self._workload.model, "probe_x")
        self._queries.append(array_digest(x_val.astype(np.float32)))
        return explicit_reference(x_val, self._hidden_weights, self._workload)["gated"].astype(np.float32)

    @property
    def query_digests(self) -> list[str]:
        return list(self._queries)

    @property
    def query_count(self) -> int:
        return len(self._queries)


def _logit(r: np.ndarray) -> np.ndarray:
    clipped = np.clip(r, 1e-12, 1.0 - 1e-12)
    return np.log(clipped / (1.0 - clipped))


def _least_squares(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    valid = np.isfinite(target)
    if int(np.count_nonzero(valid)) < features.shape[1]:
        raise ContractError("insufficient informative samples for least-squares gate fit")
    return np.linalg.lstsq(features[valid], target[valid], rcond=None)[0]


def discover_gate_from_probes(
    oracle: GateOracle,
    pub_weights: dict[str, np.ndarray],
    w: MlaWorkload,
    probe_xs: list[np.ndarray],
    forced_hypothesis: str | None = None,
) -> dict[str, Any]:
    """Discover gate mode and fit wg strictly from probe_xs via the opaque GateOracle (no wg access)."""
    validate_workload(w)
    if "wg" in pub_weights:
        raise ContractError("anti-leakage violation: wg must not be present in public_weights")
    if not probe_xs:
        raise ContractError("probe_xs must be non-empty")
    if forced_hypothesis is not None and forced_hypothesis not in GATE_MODES:
        raise ContractError(f"invalid forced_hypothesis {forced_hypothesis!r}")

    ratio_blocks = []
    feature_blocks = []
    probe_digests = []
    for x in probe_xs:
        x_val = validate_matrix_2d(x, w.total_tokens, w.model, "probe_x").astype(np.float32)
        probe_digests.append(array_digest(x_val))
        z = oracle.query(x_val).astype(np.float64)
        o = explicit_reference(x_val, pub_weights, w, gate_mode_override="none")["attn"]
        safe_o = np.where(np.abs(o) > RATIO_FLOOR, o, 1.0)
        ratios = np.where(np.abs(o) > RATIO_FLOOR, z / safe_o, np.nan)
        ratio_blocks.append(ratios)
        feature_blocks.append(x_val[w.prefix_tokens :].astype(np.float64))

    all_ratios = np.concatenate(ratio_blocks, axis=0)
    features = np.concatenate(feature_blocks, axis=0)

    if float(np.nanmax(np.abs(all_ratios - 1.0))) < CLASSIFY_EPS:
        inferred = "none"
    else:
        per_head = all_ratios.reshape(all_ratios.shape[0], w.heads, w.value)
        spread = np.nanmax(per_head, axis=2) - np.nanmin(per_head, axis=2)
        inferred = "head" if float(np.nanmax(spread)) < CLASSIFY_EPS else "channel"

    hypothesis = forced_hypothesis if forced_hypothesis is not None else inferred
    wg_fit: np.ndarray | None
    if hypothesis == "none":
        wg_fit = None
    else:
        logits = _logit(all_ratios)
        if hypothesis == "channel":
            cols = [_least_squares(features, logits[:, j]) for j in range(w.channels)]
        else:
            per_head = logits.reshape(logits.shape[0], w.heads, w.value)
            with np.errstate(all="ignore"):
                means = np.nanmean(per_head, axis=2)
            cols = [_least_squares(features, means[:, h]) for h in range(w.heads)]
        wg_fit = np.stack(cols, axis=1)

    return {
        "inferred_gate": inferred,
        "hypothesis_used": hypothesis,
        "wg_fit": wg_fit,
        "probe_digests": probe_digests,
        "queries_used": len(probe_xs),
    }


def run_probe_discovery_suite(base_seed: int) -> dict[str, Any]:
    """Run disjoint black-box gate discovery across channel/head/none + negative control."""
    probe_w_base = dict(mode="prefill", prefix_tokens=0, query_tokens=16, model=24, heads=4, latent=16, content=8, shared=4, value=6)
    specs = [
        ("probe_channel_gate", "channel", None, True),
        ("probe_head_gate", "head", None, True),
        ("probe_none_gate_control", "none", None, True),
        ("probe_wrong_hypothesis_negative", "channel", "head", False),
    ]
    records: list[dict[str, Any]] = []
    for name, true_mode, forced_hyp, expected_pass in specs:
        w = MlaWorkload(name=name, gate_mode=true_mode, **probe_w_base)
        w_seed = derive_seed(base_seed, "probe_weights", name)
        weights = make_weights(w, w_seed)
        oracle = GateOracle(weights, w)
        pub = public_weights(weights)

        probe_xs = [
            make_sequence_input(w, derive_seed(base_seed, "probe_train", name, i))
            for i in range(4)
        ]
        heldout_xs = [
            make_sequence_input(w, derive_seed(base_seed, "probe_heldout", name, i))
            for i in range(3)
        ]
        disc = discover_gate_from_probes(oracle, pub, w, probe_xs, forced_hypothesis=forced_hyp)
        heldout_digests = [array_digest(x) for x in heldout_xs]
        disjoint = set(disc["probe_digests"]).isdisjoint(heldout_digests)
        oracle_only_saw_probes = oracle.query_digests == disc["probe_digests"]

        # Evaluate frozen discovered predictor on disjoint heldout inputs (without calling oracle during fit)
        preds = []
        truths = []
        for x in heldout_xs:
            attn = explicit_reference(x, pub, w, gate_mode_override="none")["attn"]
            pred = attn * _gate_values_ref(x[w.prefix_tokens :].astype(np.float64), disc["wg_fit"], disc["hypothesis_used"], w)
            preds.append(pred.astype(np.float32))
            truths.append(explicit_reference(x, weights, w)["gated"])

        pred_cat = np.ascontiguousarray(np.concatenate(preds, axis=0), dtype=np.float32)
        truth_cat = np.concatenate(truths, axis=0)
        cmp_res = compare(truth_cat, pred_cat, path="cpu")
        classification_ok = disc["inferred_gate"] == true_mode
        ok = bool(classification_ok and disjoint and oracle_only_saw_probes and (cmp_res["pass"] == expected_pass))

        rec = {
            "name": name,
            "true_gate": true_mode,
            "inferred_gate": disc["inferred_gate"],
            "hypothesis_used": disc["hypothesis_used"],
            "classification_ok": classification_ok,
            "queries_used": disc["queries_used"],
            "probe_input_digests": disc["probe_digests"],
            "heldout_input_digests": heldout_digests,
            "inputs_disjoint": disjoint,
            "oracle_only_saw_probes": oracle_only_saw_probes,
            "compare": cmp_res,
            "expected_pass": expected_pass,
            "ok": ok,
        }
        rec["evidence_digest"] = record_digest("rek.neon90.probe_case", rec, exclude="evidence_digest")
        records.append(rec)

    return {
        "visibility_declaration": {
            "access_level": "O2_partial_weights_blackbox_gate",
            "public_inputs": ["wq", "wqs", "wdkv", "wks", "wuk", "wuv", "wo", "workload_dims"],
            "hidden_from_discoverer": ["true_gate_mode", "wg", "heldout_inputs", "heldout_outputs"],
            "blackbox_observable": "pre-wo gated attention float32 output on submitted probe_x",
            "not_O0_note": "Attention weights are declared public; this is partial-visibility black-box gate discovery, not O0 full-kernel discovery.",
        },
        "cases": records,
        "all_ok": all(r["ok"] for r in records),
        "positive_passed": sum(1 for r in records if r["expected_pass"] and r["compare"]["pass"]),
        "positive_total": sum(1 for r in records if r["expected_pass"]),
        "negative_controls_rejected": sum(1 for r in records if (not r["expected_pass"]) and (not r["compare"]["pass"])),
        "negative_controls_total": sum(1 for r in records if not r["expected_pass"]),
    }


# ---------------------------------------------------------------------------
# Workload suites (strictly disjoint dev search vs fresh held-out evaluation)
# ---------------------------------------------------------------------------

def default_dev_workloads() -> list[MlaWorkload]:
    return [
        MlaWorkload("dev_prefill_t128_h6_l96_ch", "prefill", "channel", 0, 128, 64, 6, 96, 16, 8, 16),
        MlaWorkload("dev_prefill_t192_h8_l128_hd", "prefill", "head", 0, 192, 64, 8, 128, 16, 8, 16),
        MlaWorkload("dev_decode_s192_q1_h6_l96_ch", "decode", "channel", 192, 1, 64, 6, 96, 16, 8, 16),
        MlaWorkload("dev_decode_s320_q4_h8_l128_no", "decode", "none", 320, 4, 64, 8, 128, 16, 8, 16),
    ]


def default_fresh_workloads() -> list[MlaWorkload]:
    return [
        MlaWorkload("fresh_prefill_t160_h8_l96_ch", "prefill", "channel", 0, 160, 64, 8, 96, 16, 8, 16),
        MlaWorkload("fresh_prefill_t256_h8_l128_hd", "prefill", "head", 0, 256, 80, 8, 128, 16, 8, 16),
        MlaWorkload("fresh_prefill_t224_h6_l112_no", "prefill", "none", 0, 224, 64, 6, 112, 16, 8, 16),
        MlaWorkload("fresh_decode_s256_q1_h8_l96_ch", "decode", "channel", 256, 1, 64, 8, 96, 16, 8, 16),
        MlaWorkload("fresh_decode_s384_q1_h8_l128_hd", "decode", "head", 384, 1, 80, 8, 128, 16, 8, 16),
        MlaWorkload("fresh_decode_s512_q4_h6_l112_no", "decode", "none", 512, 4, 64, 6, 112, 16, 8, 16),
    ]


def shape_signature(w: MlaWorkload) -> tuple[Any, ...]:
    return (w.mode, w.prefix_tokens, w.query_tokens, w.model, w.heads, w.latent, w.content, w.shared, w.value)


# ---------------------------------------------------------------------------
# Bounded measured optimization search + frozen REK policy selection
# ---------------------------------------------------------------------------

def run_bounded_optimization_search(
    dev_workloads: list[MlaWorkload],
    base_seed: int,
    search_pairs: int,
    warmup: int,
    target_block_ms: float,
    bootstrap_samples: int,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bounded measured optimization search on dev workloads retaining all winners, losers, and failures."""
    t_search0 = time.perf_counter()
    candidate_names = [s.name for s in CANDIDATE_SCHEDULES]
    per_workload_results: list[dict[str, Any]] = []
    # Aggregate relative speed score per regime: geometric mean of throughput_ratio_vs_fastest across dev workloads
    regime_ratios: dict[str, dict[str, list[float]]] = {"prefill": {}, "decode": {}}
    regime_valid_counts: dict[str, dict[str, int]] = {"prefill": {}, "decode": {}}

    for w in dev_workloads:
        validate_workload(w)
        char = characterize_workload(w)
        w_seed = derive_seed(base_seed, "dev_weights", w.name)
        val_seed = derive_seed(base_seed, "dev_validation", w.name)
        tim_seed = derive_seed(base_seed, "dev_timing", w.name)
        weights64 = make_weights(w, w_seed)
        weights32 = cast_weights(weights64, np.float32)

        x_val = make_sequence_input(w, val_seed)
        x_tim = make_sequence_input(w, tim_seed)
        val_inp = build_runtime_input(x_val, weights32, w)
        tim_inp = build_runtime_input(x_tim, weights32, w)
        if val_inp.x_full_digest == tim_inp.x_full_digest:
            raise ContractError("dev validation and timing inputs collided")

        ref_val = explicit_reference(x_val, weights64, w)["out"]
        ref_tim = explicit_reference(x_tim, weights64, w)["out"]

        standalone_fn, standalone_prep_ms = prepare_schedule(STANDALONE_SCHEDULE, weights32, w)
        cand_records: list[dict[str, Any]] = []

        for sched_name in candidate_names:
            spec = SCHEDULE_MAP[sched_name]
            t_trial0 = time.perf_counter()
            if sched_name == STANDALONE_SCHEDULE:
                fn, prep_ms = standalone_fn, standalone_prep_ms
            else:
                fn, prep_ms = prepare_schedule(sched_name, weights32, w)

            val_res = validate_schedule_output(fn, val_inp, ref_val, w)
            trial_rec: dict[str, Any] = {
                "phase": "dev_search",
                "workload": w.name,
                "mode": w.mode,
                "schedule": sched_name,
                "family": spec.family,
                "is_negative_control": spec.is_negative_control,
                "prepare_ms": prep_ms,
                "validation": val_res,
                "timing": None,
                "status": "rejected_validation_failed",
                "timestamp_utc": utc_now(),
            }

            if val_res["pass"]:
                tim_res = run_paired_timing(
                    baseline_fn=standalone_fn,
                    candidate_fn=fn,
                    timing_inp=tim_inp,
                    ref64_timing=ref_tim,
                    w=w,
                    n_pairs=search_pairs,
                    warmup=warmup,
                    target_block_ms=target_block_ms,
                    seed=derive_seed(base_seed, "dev_pair_order", w.name, sched_name),
                    bootstrap_samples=bootstrap_samples,
                )
                trial_rec["timing"] = {k: v for k, v in tim_res.items() if k != "pairs"}
                trial_rec["timing_pair_count"] = len(tim_res["pairs"])
                if tim_res["timing_correctness_ok"]:
                    trial_rec["status"] = "valid_measured"
                else:
                    trial_rec["status"] = "rejected_timing_check_failed"
            else:
                trial_rec["rejection_reason"] = val_res.get("reason", "validation_failed")

            trial_rec["trial_wall_ms"] = (time.perf_counter() - t_trial0) * 1e3
            cand_records.append(trial_rec)

        valid_cands = [r for r in cand_records if r["status"] == "valid_measured"]
        if not valid_cands:
            raise ContractError(f"no valid candidate survived dev search for {w.name}")

        fastest = min(valid_cands, key=lambda r: r["timing"]["candidate_stats"]["median_us"])
        fastest_us = fastest["timing"]["candidate_stats"]["median_us"]

        for r in cand_records:
            if r["status"] == "valid_measured":
                med_us = r["timing"]["candidate_stats"]["median_us"]
                ratio = float(fastest_us / max(med_us, 1e-12))
                r["throughput_ratio_vs_fastest"] = ratio
                r["outcome"] = "winner" if r["schedule"] == fastest["schedule"] else "loser_slower"
                regime_ratios[w.mode].setdefault(r["schedule"], []).append(ratio)
                regime_valid_counts[w.mode][r["schedule"]] = regime_valid_counts[w.mode].get(r["schedule"], 0) + 1
            else:
                r["throughput_ratio_vs_fastest"] = 0.0
                r["outcome"] = "rejected_negative_control" if r["is_negative_control"] else "rejected_failure"
            r["evidence_digest"] = record_digest("rek.neon90.trial", r, exclude="evidence_digest")
            history.append(r)

        per_workload_results.append({
            "workload": w.to_dict(),
            "characterization": char,
            "input_digests": {
                "weights_digest": weights_digest(weights64),
                "validation_digest": val_inp.x_full_digest,
                "timing_digest": tim_inp.x_full_digest,
                "validation_timing_disjoint": val_inp.x_full_digest != tim_inp.x_full_digest,
            },
            "winner": fastest["schedule"],
            "winner_median_us": fastest_us,
            "candidates": cand_records,
        })

    # Derive deterministic frozen REK selection policy per regime from dev measurements ONLY
    mode_counts = {
        mode: sum(1 for w in dev_workloads if w.mode == mode)
        for mode in WORKLOAD_MODES
    }
    selected_by_mode: dict[str, str] = {}
    regime_rankings: dict[str, list[dict[str, Any]]] = {}
    for mode in WORKLOAD_MODES:
        ranked: list[dict[str, Any]] = []
        for sched_name, ratios in sorted(regime_ratios[mode].items()):
            if regime_valid_counts[mode].get(sched_name, 0) != mode_counts[mode]:
                continue
            geomean_ratio = float(math.exp(sum(math.log(max(v, 1e-12)) for v in ratios) / len(ratios)))
            min_ratio = float(min(ratios))
            ranked.append({
                "schedule": sched_name,
                "family": SCHEDULE_MAP[sched_name].family,
                "dev_valid_workloads": len(ratios),
                "geomean_throughput_ratio_vs_fastest": geomean_ratio,
                "min_throughput_ratio_vs_fastest": min_ratio,
            })
        ranked.sort(key=lambda r: (-r["geomean_throughput_ratio_vs_fastest"], -r["min_throughput_ratio_vs_fastest"], r["schedule"]))
        regime_rankings[mode] = ranked
        selected_by_mode[mode] = ranked[0]["schedule"] if ranked else STANDALONE_SCHEDULE

    frozen_policy: dict[str, Any] = {
        "schema": "rek.neon90.policy/1",
        "selection_rule": "regime_best_geomean_dev_verified",
        "frozen_before_fresh_eval": True,
        "selected_by_mode": selected_by_mode,
        "selected_family_by_mode": {m: SCHEDULE_MAP[s].family for m, s in selected_by_mode.items()},
        "fallback_schedule": STANDALONE_SCHEDULE,
        "regime_rankings": regime_rankings,
        "dev_workload_names": [w.name for w in dev_workloads],
    }
    frozen_policy["policy_digest"] = record_digest("rek.neon90.policy", frozen_policy, exclude="policy_digest")

    total_trials = sum(len(r["candidates"]) for r in per_workload_results)
    rejected_controls = sum(
        1 for r in per_workload_results for c in r["candidates"]
        if c["is_negative_control"] and c["status"] != "valid_measured"
    )
    total_controls = sum(
        1 for r in per_workload_results for c in r["candidates"]
        if c["is_negative_control"]
    )
    return {
        "search_budget": {
            "max_candidates_per_workload": len(candidate_names),
            "dev_workloads_count": len(dev_workloads),
            "total_trials_executed": total_trials,
            "search_pairs_per_candidate": search_pairs,
            "search_wall_seconds": float(time.perf_counter() - t_search0),
        },
        "negative_controls_retained": {
            "total": total_controls,
            "rejected": rejected_controls,
            "all_rejected": rejected_controls == total_controls,
        },
        "dev_results": per_workload_results,
        "frozen_policy": frozen_policy,
    }


def select_schedule(frozen_policy: dict[str, Any], w: MlaWorkload) -> tuple[str, str]:
    """Deterministically apply the frozen REK policy to an unseen workload without peeking at fresh timings."""
    validate_workload(w)
    by_mode = frozen_policy.get("selected_by_mode", {})
    chosen = by_mode.get(w.mode, frozen_policy.get("fallback_schedule", STANDALONE_SCHEDULE))
    if chosen not in SCHEDULE_MAP or SCHEDULE_MAP[chosen].is_negative_control:
        raise ContractError(f"frozen policy selected invalid schedule {chosen!r}")
    reason = (
        f"frozen policy {frozen_policy.get('policy_digest', '')[:12]} selected "
        f"{chosen} for mode={w.mode} based on dev-verified geomean throughput ranking"
    )
    return chosen, reason


# ---------------------------------------------------------------------------
# Fresh held-out shape evaluation: frozen standalone vs REK-selected vs all comparators
# ---------------------------------------------------------------------------

def evaluate_fresh_workload(
    w: MlaWorkload,
    frozen_policy: dict[str, Any],
    base_seed: int,
    eval_pairs: int,
    warmup: int,
    target_block_ms: float,
    bootstrap_samples: int,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    validate_workload(w)
    t_case0 = time.perf_counter()
    char = characterize_workload(w)

    w_seed = derive_seed(base_seed, "fresh_weights", w.name)
    val_seed = derive_seed(base_seed, "fresh_validation", w.name)
    tim_seed = derive_seed(base_seed, "fresh_timing", w.name)

    weights64 = make_weights(w, w_seed)
    weights32 = cast_weights(weights64, np.float32)
    x_val = make_sequence_input(w, val_seed)
    x_tim = make_sequence_input(w, tim_seed)
    val_inp = build_runtime_input(x_val, weights32, w)
    tim_inp = build_runtime_input(x_tim, weights32, w)
    if val_inp.x_full_digest == tim_inp.x_full_digest:
        raise ContractError("fresh validation and timing inputs collided")

    ref_val = explicit_reference(x_val, weights64, w)["out"]
    ref_tim = explicit_reference(x_tim, weights64, w)["out"]

    rek_choice, rek_reason = select_schedule(frozen_policy, w)

    prepared: dict[str, tuple[Callable[[PreparedInput], np.ndarray], float]] = {}
    for spec in CANDIDATE_SCHEDULES:
        prepared[spec.name] = prepare_schedule(spec.name, weights32, w)
    standalone_fn, _ = prepared[STANDALONE_SCHEDULE]

    comparators: dict[str, dict[str, Any]] = {}
    for spec in CANDIDATE_SCHEDULES:
        t_trial0 = time.perf_counter()
        fn, prep_ms = prepared[spec.name]
        val_res = validate_schedule_output(fn, val_inp, ref_val, w)
        comp_rec: dict[str, Any] = {
            "schedule": spec.name,
            "family": spec.family,
            "is_negative_control": spec.is_negative_control,
            "prepare_ms": prep_ms,
            "validation": val_res,
            "correct": bool(val_res["pass"]),
            "timing": None,
            "status": "rejected_validation_failed",
        }
        if val_res["pass"]:
            tim_res = run_paired_timing(
                baseline_fn=standalone_fn,
                candidate_fn=fn,
                timing_inp=tim_inp,
                ref64_timing=ref_tim,
                w=w,
                n_pairs=eval_pairs,
                warmup=warmup,
                target_block_ms=target_block_ms,
                seed=derive_seed(base_seed, "fresh_pair_order", w.name, spec.name),
                bootstrap_samples=bootstrap_samples,
            )
            comp_rec["timing"] = {k: v for k, v in tim_res.items() if k != "pairs"}
            comp_rec["timing_pair_count"] = len(tim_res["pairs"])
            comp_rec["correct"] = bool(val_res["pass"] and tim_res["timing_correctness_ok"])
            comp_rec["status"] = "correct_measured" if comp_rec["correct"] else "rejected_timing_check_failed"
        else:
            comp_rec["rejection_reason"] = val_res.get("reason", "validation_failed")

        comparators[spec.name] = comp_rec
        hist_entry = {
            "phase": "fresh_eval",
            "workload": w.name,
            "mode": w.mode,
            "schedule": spec.name,
            "family": spec.family,
            "is_negative_control": spec.is_negative_control,
            "correct": comp_rec["correct"],
            "status": comp_rec["status"],
            "validation_max_norm_error": val_res.get("max_norm_error"),
            "median_us": comp_rec["timing"]["candidate_stats"]["median_us"] if comp_rec["timing"] else None,
            "variance_us2": comp_rec["timing"]["candidate_stats"]["variance_us2"] if comp_rec["timing"] else None,
            "trial_wall_ms": (time.perf_counter() - t_trial0) * 1e3,
            "timestamp_utc": utc_now(),
        }
        hist_entry["evidence_digest"] = record_digest("rek.neon90.trial", hist_entry, exclude="evidence_digest")
        history.append(hist_entry)

    correct_comparators = [c for c in comparators.values() if c["correct"] and c["timing"] is not None]
    if not correct_comparators:
        raise ContractError(f"no correct measured comparator for fresh workload {w.name}")

    fastest = min(correct_comparators, key=lambda c: c["timing"]["candidate_stats"]["median_us"])
    fastest_name = fastest["schedule"]
    fastest_us = fastest["timing"]["candidate_stats"]["median_us"]
    fastest_calls_s = fastest["timing"]["candidate_stats"]["throughput_calls_per_s"]
    fastest_tok_s = fastest["timing"]["candidate_stats"]["throughput_query_tokens_per_s"]

    # Direct randomized paired warm comparison: frozen_standalone vs rek_selected
    rek_vs_standalone = comparators[rek_choice]["timing"]

    # Direct randomized paired warm comparison vs fastest correct comparator (handles same-schedule cleanly)
    def score_method(method_name: str) -> dict[str, Any]:
        c = comparators[method_name]
        if not c["correct"] or c["timing"] is None:
            return {
                "schedule": method_name,
                "family": c["family"],
                "correct": False,
                "validation": c["validation"],
                "median_us": None,
                "variance_us2": None,
                "std_us": None,
                "p10_us": None,
                "p90_us": None,
                "throughput_calls_per_s": 0.0,
                "throughput_query_tokens_per_s": 0.0,
                "throughput_ratio_vs_fastest": 0.0,
                "paired_ratio_vs_fastest": None,
                "meets_90pct_gate": False,
            }
        stats = c["timing"]["candidate_stats"]
        if method_name == fastest_name:
            ratio = 1.0
            paired_fastest = {
                "same_as_fastest": True,
                "median_ratio_fastest_over_method": 1.0,
                "throughput_ratio_from_pairs": 1.0,
                "verdict": "identical_comparator",
            }
        else:
            direct = run_paired_timing(
                baseline_fn=prepared[fastest_name][0],
                candidate_fn=prepared[method_name][0],
                timing_inp=tim_inp,
                ref64_timing=ref_tim,
                w=w,
                n_pairs=eval_pairs,
                warmup=warmup,
                target_block_ms=target_block_ms,
                seed=derive_seed(base_seed, "fresh_vs_fastest", w.name, method_name, fastest_name),
                bootstrap_samples=bootstrap_samples,
            )
            # In direct: baseline = fastest, candidate = method.
            # ratio_base_over_cand = fastest_us / method_us = method_throughput / fastest_throughput!
            ratio = float(direct["paired_analysis"]["median_ratio"])
            paired_fastest = {
                "same_as_fastest": False,
                "fastest_comparator": fastest_name,
                "throughput_ratio_from_pairs": ratio,
                "ci95_throughput_ratio": direct["paired_analysis"]["ci95"],
                "verdict": direct["paired_analysis"]["verdict"],
                "method_median_us_in_pair": direct["candidate_stats"]["median_us"],
                "fastest_median_us_in_pair": direct["baseline_stats"]["median_us"],
                "pair_ratio_variance": direct["pair_ratios_summary"]["variance"],
            }
        # Also record unpaired median ratio from the full comparator sweep for transparency
        sweep_ratio = float(fastest_us / max(stats["median_us"], 1e-12))
        meets_90 = bool(c["correct"] and ratio >= THROUGHPUT_GATE_RATIO)
        return {
            "schedule": method_name,
            "family": c["family"],
            "correct": True,
            "validation": c["validation"],
            "median_us": stats["median_us"],
            "variance_us2": stats["variance_us2"],
            "std_us": stats["std_us"],
            "cv": stats["cv"],
            "p10_us": stats["p10_us"],
            "p90_us": stats["p90_us"],
            "throughput_calls_per_s": stats["throughput_calls_per_s"],
            "throughput_query_tokens_per_s": stats["throughput_query_tokens_per_s"],
            "throughput_ratio_vs_fastest": ratio,
            "sweep_throughput_ratio_vs_fastest": sweep_ratio,
            "paired_vs_fastest": paired_fastest,
            "meets_90pct_gate": meets_90,
        }

    standalone_score = score_method(STANDALONE_SCHEDULE)
    rek_score = score_method(rek_choice)
    rek_score["selection_reason"] = rek_reason
    if rek_vs_standalone is not None:
        rek_score["paired_vs_frozen_standalone"] = {
            "median_speedup": rek_vs_standalone["paired_analysis"].get("median_ratio"),
            "ci95_speedup": rek_vs_standalone["paired_analysis"].get("ci95"),
            "verdict": rek_vs_standalone["paired_analysis"].get("verdict"),
            "reason": rek_vs_standalone["paired_analysis"].get("reason"),
            "n_pairs": rek_vs_standalone["n_pairs"],
            "reps": rek_vs_standalone["reps"],
            "timer_limited": rek_vs_standalone["timer_limited"],
        }

    # Compact per-comparator summary preserving every loser and rejected negative control
    comparator_summary = []
    for name, c in comparators.items():
        st = c["timing"]["candidate_stats"] if c["timing"] else None
        comparator_summary.append({
            "schedule": name,
            "family": c["family"],
            "is_negative_control": c["is_negative_control"],
            "correct": c["correct"],
            "status": c["status"],
            "prepare_ms": c["prepare_ms"],
            "max_abs_error": c["validation"].get("max_abs_error"),
            "max_norm_error": c["validation"].get("max_norm_error"),
            "reason": c["validation"].get("reason"),
            "median_us": st["median_us"] if st else None,
            "variance_us2": st["variance_us2"] if st else None,
            "std_us": st["std_us"] if st else None,
            "throughput_calls_per_s": st["throughput_calls_per_s"] if st else 0.0,
            "sweep_throughput_ratio_vs_fastest": (
                float(fastest_us / max(st["median_us"], 1e-12)) if (c["correct"] and st) else 0.0
            ),
            "is_fastest_correct": name == fastest_name,
        })

    case_rec: dict[str, Any] = {
        "case_id": w.name,
        "workload": w.to_dict(),
        "characterization": char,
        "input_digests": {
            "weights_digest": weights_digest(weights64),
            "validation_input_digest": val_inp.x_full_digest,
            "timing_input_digest": tim_inp.x_full_digest,
            "validation_reference_digest": array_digest(ref_val),
            "timing_reference_digest": array_digest(ref_tim),
            "validation_timing_disjoint": val_inp.x_full_digest != tim_inp.x_full_digest,
        },
        "fastest_correct_comparator": {
            "schedule": fastest_name,
            "family": SCHEDULE_MAP[fastest_name].family,
            "median_us": fastest_us,
            "throughput_calls_per_s": fastest_calls_s,
            "throughput_query_tokens_per_s": fastest_tok_s,
        },
        "frozen_standalone": standalone_score,
        "rek_selected": rek_score,
        "scores": {
            "frozen_standalone": {
                "correctness_pass": standalone_score["correct"],
                "throughput_ge_90pct_pass": standalone_score["meets_90pct_gate"],
                "throughput_ratio_vs_fastest": standalone_score["throughput_ratio_vs_fastest"],
            },
            "rek_selected": {
                "correctness_pass": rek_score["correct"],
                "throughput_ge_90pct_pass": rek_score["meets_90pct_gate"],
                "throughput_ratio_vs_fastest": rek_score["throughput_ratio_vs_fastest"],
            },
        },
        "comparators": comparator_summary,
        "negative_controls_rejected": all(
            (not c["correct"]) for c in comparators.values() if c["is_negative_control"]
        ),
        "case_wall_seconds": float(time.perf_counter() - t_case0),
    }
    case_rec["evidence_digest"] = record_digest("rek.neon90.case", case_rec, exclude="evidence_digest")
    return case_rec


# ---------------------------------------------------------------------------
# Full experiment runner & report assembly
# ---------------------------------------------------------------------------

def _file_sha256(path: Path) -> str | None:
    return sha256_hex(path.read_bytes()) if path.is_file() else None


def run_experiment(
    seed: int = DEFAULT_SEED,
    eval_pairs: int = 30,
    search_pairs: int = 12,
    warmup: int = 20,
    target_block_ms: float = 1.5,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    dev_workloads: list[MlaWorkload] | None = None,
    fresh_workloads: list[MlaWorkload] | None = None,
) -> dict[str, Any]:
    """Run the complete reproducible REK-90 CPU research milestone experiment."""
    if type(seed) is not int or seed < 0:
        raise ContractError("seed must be a non-negative int")
    if type(eval_pairs) is not int or eval_pairs < 2 or eval_pairs % 2 != 0:
        raise ContractError("eval_pairs must be an even int >= 2")
    if type(search_pairs) is not int or search_pairs < 2 or search_pairs % 2 != 0:
        raise ContractError("search_pairs must be an even int >= 2")
    if type(warmup) is not int or warmup < 0:
        raise ContractError("warmup must be an int >= 0")
    if not isinstance(target_block_ms, (int, float)) or isinstance(target_block_ms, bool) or not math.isfinite(target_block_ms) or target_block_ms <= 0:
        raise ContractError("target_block_ms must be a finite positive number")
    if type(bootstrap_samples) is not int or bootstrap_samples < 50:
        raise ContractError("bootstrap_samples must be an int >= 50")

    devs = list(dev_workloads) if dev_workloads is not None else default_dev_workloads()
    freshes = list(fresh_workloads) if fresh_workloads is not None else default_fresh_workloads()
    if not devs or len(freshes) < 4:
        raise ContractError("need >= 1 dev workload and >= 4 fresh workloads")

    dev_sigs = {shape_signature(w) for w in devs}
    fresh_sigs = {shape_signature(w) for w in freshes}
    shapes_disjoint = dev_sigs.isdisjoint(fresh_sigs)
    if not shapes_disjoint:
        raise ContractError("anti-leakage violation: fresh evaluation shapes must be disjoint from dev search shapes")

    t_start = time.perf_counter()
    started_utc = utc_now()
    history: list[dict[str, Any]] = []

    env = characterize_cpu(seed)
    probe_discovery = run_probe_discovery_suite(seed)
    opt_search = run_bounded_optimization_search(
        dev_workloads=devs,
        base_seed=seed,
        search_pairs=search_pairs,
        warmup=warmup,
        target_block_ms=target_block_ms,
        bootstrap_samples=bootstrap_samples,
        history=history,
    )
    frozen_policy = opt_search["frozen_policy"]

    cases = [
        evaluate_fresh_workload(
            w=w,
            frozen_policy=frozen_policy,
            base_seed=seed,
            eval_pairs=eval_pairs,
            warmup=warmup,
            target_block_ms=target_block_ms,
            bootstrap_samples=bootstrap_samples,
            history=history,
        )
        for w in freshes
    ]

    n_cases = len(cases)
    standalone_correct = sum(1 for c in cases if c["scores"]["frozen_standalone"]["correctness_pass"])
    standalone_ge90 = sum(1 for c in cases if c["scores"]["frozen_standalone"]["throughput_ge_90pct_pass"])
    rek_correct = sum(1 for c in cases if c["scores"]["rek_selected"]["correctness_pass"])
    rek_ge90 = sum(1 for c in cases if c["scores"]["rek_selected"]["throughput_ge_90pct_pass"])

    standalone_ratios = [c["scores"]["frozen_standalone"]["throughput_ratio_vs_fastest"] for c in cases]
    rek_ratios = [c["scores"]["rek_selected"]["throughput_ratio_vs_fastest"] for c in cases]
    rek_faster_count = sum(
        1 for c in cases
        if c["rek_selected"].get("paired_vs_frozen_standalone", {}).get("verdict") == "faster_in_session"
    )
    any_timer_limited = any(
        bool(c["rek_selected"].get("paired_vs_frozen_standalone", {}).get("timer_limited", False))
        for c in cases
    )
    # Single-schedule ablation: how well does ANY single frozen valid schedule score across all fresh cases?
    single_schedule_ablation = []
    for spec in CANDIDATE_SCHEDULES:
        if spec.is_negative_control:
            continue
        ok_cnt = 0
        ge90_cnt = 0
        ratios_s = []
        for c in cases:
            match = next(comp for comp in c["comparators"] if comp["schedule"] == spec.name)
            if match["correct"]:
                ok_cnt += 1
            r_val = float(match["sweep_throughput_ratio_vs_fastest"])
            ratios_s.append(r_val)
            if match["correct"] and r_val >= THROUGHPUT_GATE_RATIO:
                ge90_cnt += 1
        single_schedule_ablation.append({
            "schedule": spec.name,
            "family": spec.family,
            "correctness_passed": ok_cnt,
            "throughput_ge_90pct_passed": ge90_cnt,
            "total": n_cases,
            "min_sweep_ratio_vs_fastest": float(min(ratios_s)),
            "median_sweep_ratio_vs_fastest": float(np.median(ratios_s)),
        })
    single_schedule_ablation.sort(
        key=lambda x: (-x["throughput_ge_90pct_passed"], -x["min_sweep_ratio_vs_fastest"], x["schedule"])
    )

    all_neg_controls_rejected = bool(
        opt_search["negative_controls_retained"]["all_rejected"]
        and all(c["negative_controls_rejected"] for c in cases)
        and probe_discovery["negative_controls_rejected"] == probe_discovery["negative_controls_total"]
    )
    threshold_90_established = bool(
        rek_correct == n_cases
        and rek_ge90 == n_cases
        and all_neg_controls_rejected
        and shapes_disjoint
        and (not any_timer_limited)
    )

    src_dir = Path(__file__).resolve().parent
    config = {
        "seed": seed,
        "eval_pairs": eval_pairs,
        "search_pairs": search_pairs,
        "warmup": warmup,
        "target_block_ms": float(target_block_ms),
        "bootstrap_samples": bootstrap_samples,
        "throughput_gate_ratio": THROUGHPUT_GATE_RATIO,
        "numerical_tolerance": {
            "path": "cpu",
            "atol": TOLERANCES["cpu"][0],
            "rtol": TOLERANCES["cpu"][1],
            "rule": "rek.contracts.compare(expected_f64, actual_f32, path='cpu')",
        },
        "standalone_schedule": STANDALONE_SCHEDULE,
        "candidate_schedules": [asdict(s) for s in CANDIDATE_SCHEDULES],
    }

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "config": config,
        "environment": env,
        "visibility_contract": {
            "probe_discovery": probe_discovery["visibility_declaration"],
            "optimization_search": {
                "dev_shapes_disjoint_from_fresh": shapes_disjoint,
                "validation_inputs_disjoint_from_timing": all(
                    r["input_digests"]["validation_timing_disjoint"] for r in opt_search["dev_results"]
                ),
                "policy_frozen_before_fresh_eval": bool(frozen_policy["frozen_before_fresh_eval"]),
                "policy_digest": frozen_policy["policy_digest"],
            },
            "fresh_evaluation": {
                "validation_inputs_disjoint_from_timing": all(
                    c["input_digests"]["validation_timing_disjoint"] for c in cases
                ),
                "fresh_workloads_count": n_cases,
            },
        },
        "probe_discovery": probe_discovery,
        "optimization_search": opt_search,
        "cases": cases,
        "summary": {
            "fresh_workloads_total": n_cases,
            "frozen_standalone": {
                "schedule": STANDALONE_SCHEDULE,
                "correctness_passed": standalone_correct,
                "correctness_total": n_cases,
                "throughput_ge_90pct_passed": standalone_ge90,
                "throughput_ge_90pct_total": n_cases,
                "min_throughput_ratio_vs_fastest": float(min(standalone_ratios)),
                "median_throughput_ratio_vs_fastest": float(np.median(standalone_ratios)),
            },
            "rek_selected": {
                "selected_by_mode": frozen_policy["selected_by_mode"],
                "correctness_passed": rek_correct,
                "correctness_total": n_cases,
                "throughput_ge_90pct_passed": rek_ge90,
                "throughput_ge_90pct_total": n_cases,
                "min_throughput_ratio_vs_fastest": float(min(rek_ratios)),
                "median_throughput_ratio_vs_fastest": float(np.median(rek_ratios)),
                "faster_than_frozen_standalone_count": rek_faster_count,
            },
            "probe_discovery_all_ok": probe_discovery["all_ok"],
            "all_negative_controls_rejected": all_neg_controls_rejected,
            "any_timer_limited_flag": any_timer_limited,
            "single_schedule_ablation": single_schedule_ablation,
            "claims": {
                "threshold_90pct_established_on_fresh_cpu_suite": threshold_90_established,
                "beats_frozen_standalone_on_all_fresh_cpu_cases": bool(rek_faster_count == n_cases),
                "gpu_or_etched_performance_claimed": False,
                "agent_impact_claimed": False,
                "claim_scope_note": (
                    "Measured strictly on this CPU host with NumPy/BLAS on synthetic reduced-dimension gated MLA workloads. "
                    "No GPU, Etched accelerator, full-scale LLM, or agent-impact claim is made."
                ),
            },
        },
        "experiment_history": history,
        "limitations": [
            "CPU NumPy/BLAS execution only on a single host; no NVIDIA GPU, Triton, CUDA, or Etched accelerator access or execution.",
            "Synthetic reduced-dimension gated MLA workloads (model 64-80, heads 6-8, latent 96-128, sequence <= 516); results do not generalize automatically to full-scale models or accelerator memory hierarchies.",
            "Timing intervals describe this single host session only and are subject to OS scheduling, thermal throttling, cache state, and BLAS threading.",
            "Optimization search covers a finite pre-declared Python/NumPy schedule catalog (latent vs expanded, projection fusion, query-blocked causal tiling), not open-ended code synthesis or native C/SIMD/GPU kernel compilation.",
            "Black-box gate discovery uses declared partial visibility (public attention weights, hidden gate mode and wg); it is not O0 full-kernel discovery.",
            "No claim of LLM or autonomous agent impact is established or made by this deterministic local milestone.",
        ],
        "evidence": {
            "neon90_source_sha256": _file_sha256(src_dir / "neon90.py"),
            "baseline_mla_probe_sha256": _file_sha256(src_dir / "mla_probe.py"),
            "policy_digest": frozen_policy["policy_digest"],
            "probe_discovery_digest": framed_digest("rek.neon90.probe", [canonical_json(probe_discovery)]),
            "cases_digest": framed_digest("rek.neon90.cases", [canonical_json(cases)]),
            "history_digest": framed_digest("rek.neon90.history", [canonical_json(history)]),
        },
    }
    report["evidence"]["report_digest"] = record_digest("rek.neon90.report", report, exclude="evidence")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rek.neon90",
        description="Run REK-90 CPU gated MLA research milestone and emit JSON to stdout.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic base seed.")
    parser.add_argument("--pairs", type=int, default=30, help="Paired timing blocks per fresh comparison (even >= 2).")
    parser.add_argument("--search-pairs", type=int, default=12, help="Paired timing blocks per dev search candidate (even >= 2).")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations before timing.")
    parser.add_argument("--target-block-ms", type=float, default=1.5, help="Target block duration in ms for timing calibration.")
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES, help="Bootstrap resamples for paired CI.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        report = run_experiment(
            seed=args.seed,
            eval_pairs=args.pairs,
            search_pairs=args.search_pairs,
            warmup=args.warmup,
            target_block_ms=args.target_block_ms,
            bootstrap_samples=args.bootstrap_samples,
        )
    except ContractError as exc:
        err_obj = {"schema": SCHEMA, "error": "contract_error", "detail": str(exc)}
        sys.stdout.write(json.dumps(err_obj, sort_keys=True, indent=2) + "\n")
        return 2
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    ok = bool(
        report["probe_discovery"]["all_ok"]
        and report["summary"]["all_negative_controls_rejected"]
        and report["summary"]["rek_selected"]["correctness_passed"] == report["summary"]["fresh_workloads_total"]
    )
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())

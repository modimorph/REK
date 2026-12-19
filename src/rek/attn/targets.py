"""Public T8 dev targets: float32 attention black boxes written like library code (positives with a known spec, negatives outside the family)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .spec import AttnSpec, grouped_map, tiled_map, default_scale


@dataclass
class DevTarget:
    name: str
    positive: bool
    heads_q: int
    heads_kv: int
    head_dim: int
    fn: Callable
    truth: AttnSpec | None
    why: str


def _mask_matrix(lq, lk, causal, window):
    if causal == "none":
        return np.ones((lq, lk), dtype=bool)
    shift = lk - lq if causal == "bottom_right" else 0
    allowed = np.tril(np.ones((lq, lk), dtype=bool), k=shift)
    if window is not None:
        allowed &= ~np.tril(np.ones((lq, lk), dtype=bool), k=shift - window)
    return allowed


def _expand_heads(t, heads_q, mapping):
    heads_kv = t.shape[0]
    group = heads_q // heads_kv
    if mapping == "grouped":
        return np.repeat(t, group, axis=0)
    return np.tile(t, (group, 1, 1))


def _library_attention(q, k, v, *, scale, softcap, causal, window, empty, mapping, finite_mask=False):
    q = np.asarray(q, np.float32)
    k = _expand_heads(np.asarray(k, np.float32), q.shape[0], mapping)
    v = _expand_heads(np.asarray(v, np.float32), q.shape[0], mapping)
    logits = np.einsum("hid,hjd->hij", q, k).astype(np.float32) * np.float32(scale)
    if softcap is not None:
        logits = np.float32(softcap) * np.tanh(logits / np.float32(softcap))
    allowed = _mask_matrix(q.shape[1], k.shape[1], causal, window)
    fill = np.float32(-1e9) if finite_mask else np.float32(-np.inf)
    logits = np.where(allowed, logits, fill).astype(np.float32)
    with np.errstate(invalid="ignore"):
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs = probs / probs.sum(axis=-1, keepdims=True)
    out = np.einsum("hij,hjd->hid", probs, v).astype(np.float32)
    if empty == "zero":
        out[:, ~allowed.any(axis=1), :] = 0.0
    return out


def _spec_target(name, why, heads_q, heads_kv, head_dim, *, scale=None, softcap=None, causal="none",
                 window=None, empty="nan", mapping="grouped", finite_mask=False):
    scale = default_scale(head_dim) if scale is None else scale
    empty_truth = "uniform" if finite_mask else empty
    head_map = grouped_map(heads_q, heads_kv) if mapping == "grouped" else tiled_map(heads_q, heads_kv)
    truth = AttnSpec(heads_q, heads_kv, head_dim, scale, softcap, causal, window, empty_truth, head_map)

    def fn(q, k, v):
        return _library_attention(q, k, v, scale=scale, softcap=softcap, causal=causal, window=window,
                                  empty="nan" if finite_mask else empty, mapping=mapping, finite_mask=finite_mask)

    return DevTarget(name, True, heads_q, heads_kv, head_dim, fn, truth, why)


def positives() -> list[DevTarget]:
    return [
        _spec_target("mha_plain", "MHA, no mask, default scale", 4, 4, 8),
        _spec_target("sdpa_causal_topleft", "PyTorch is_causal: top-left, -inf fill", 4, 4, 8, causal="top_left"),
        _spec_target("flash_causal_bottomright", "FlashAttention >= 2.1: bottom-right, empty rows give 0", 4, 4, 8,
                     causal="bottom_right", empty="zero"),
        _spec_target("naive_causal_bottomright_nan", "bottom-right with -inf softmax: empty rows NaN", 2, 2, 8,
                     causal="bottom_right", empty="nan"),
        _spec_target("finite_mask_uniform", "bottom-right with -1e9 fill: empty rows average all keys", 2, 2, 8,
                     causal="bottom_right", finite_mask=True),
        _spec_target("gqa_grouped", "GQA 8:2, repeat_interleave order", 8, 2, 8, causal="bottom_right", empty="zero"),
        _spec_target("gqa_tiled", "GQA 8:2, tile order", 8, 2, 8, causal="top_left", mapping="tiled"),
        _spec_target("mqa_custom_scale", "MQA 4:1, scale 0.2", 4, 1, 8, scale=0.2),
        _spec_target("custom_scale_causal", "scale 0.5, top-left", 2, 2, 16, scale=0.5, causal="top_left"),
        _spec_target("gemma_softcap50", "softcap 50 on scaled logits", 4, 2, 8, softcap=50.0, causal="bottom_right",
                     empty="zero"),
        _spec_target("strong_softcap5", "softcap 5, scale 1.0", 2, 2, 8, scale=1.0, softcap=5.0),
        _spec_target("window4_bottomright", "sliding window 4, bottom-right, zero rows", 4, 4, 8,
                     causal="bottom_right", window=4, empty="zero"),
        _spec_target("window3_topleft_softcap", "local layer: window 3, top-left, softcap 20, NaN rows", 4, 2, 8,
                     causal="top_left", window=3, softcap=20.0, empty="nan"),
        _spec_target("window100_bottomright", "window 100 needs a long probe", 2, 1, 8, causal="bottom_right",
                     window=100, empty="zero"),
        _spec_target("window1_diag", "window 1: scale and softcap unobservable", 2, 2, 8, causal="top_left", window=1),
        _cap_before_scale_target(),
        _spec_target("min_head_dim5", "head_dim 5, GQA 6:3 grouped", 6, 3, 5, causal="bottom_right", empty="nan"),
    ]


def _cap_before_scale_target():
    scale, cap = 0.25, 12.0

    def fn(q, k, v):
        q = np.asarray(q, np.float32)
        kk = np.asarray(k, np.float32)
        vv = np.asarray(v, np.float32)
        raw = np.einsum("hid,hjd->hij", q, kk)
        logits = (np.float32(cap) * np.tanh(raw / np.float32(cap))) * np.float32(scale)
        allowed = _mask_matrix(q.shape[1], kk.shape[1], "bottom_right", None)
        logits = np.where(allowed, logits, np.float32(-np.inf))
        with np.errstate(invalid="ignore"):
            p = np.exp(logits - logits.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
        return np.einsum("hij,hjd->hid", p, vv).astype(np.float32)

    truth = AttnSpec(2, 2, 8, scale, cap * scale, "bottom_right", None, "nan", grouped_map(2, 2))
    return DevTarget("cap_before_scale", True, 2, 2, 8, fn, truth,
                     "s*c*tanh(y/c) is the same family as c'*tanh(s*y/c') with c'=s*c")


def _bf16(x):
    a = np.asarray(x, np.float32).copy()
    bits = a.view(np.uint32)
    bits &= np.uint32(0xFFFF0000)
    return a


def negatives() -> list[DevTarget]:
    base = dict(scale=default_scale(8), softcap=None, causal="bottom_right", window=None, empty="zero",
                mapping="grouped")

    def cross_head(q, k, v):
        o = _library_attention(q, k, v, **base)
        return (0.85 * o + 0.15 * np.roll(o, -1, axis=0)).astype(np.float32)

    def sigmoid_norm(q, k, v):
        q = np.asarray(q, np.float32)
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        s = np.einsum("hid,hjd->hij", q, kk) * np.float32(default_scale(q.shape[2]))
        allowed = _mask_matrix(q.shape[1], kk.shape[1], "bottom_right", None)
        w = np.where(allowed, 1.0 / (1.0 + np.exp(-s)), 0.0).astype(np.float32)
        return np.einsum("hij,hjd->hid", w, vv).astype(np.float32)

    rng = np.random.default_rng(1234)

    def dropout(q, k, v):
        q = np.asarray(q, np.float32)
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        s = np.einsum("hid,hjd->hij", q, kk) * np.float32(default_scale(q.shape[2]))
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        keep = rng.random(p.shape) >= 0.1
        p = np.where(keep, p / 0.9, 0.0).astype(np.float32)
        return np.einsum("hij,hjd->hid", p, vv).astype(np.float32)

    def alibi(q, k, v):
        q = np.asarray(q, np.float32)
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        lq, lk = q.shape[1], kk.shape[1]
        s = np.einsum("hid,hjd->hij", q, kk) * np.float32(default_scale(q.shape[2]))
        slopes = np.float32(2.0) ** (-np.arange(1, q.shape[0] + 1, dtype=np.float32))
        dist = np.abs(np.arange(lq)[:, None] + lk - lq - np.arange(lk)[None, :]).astype(np.float32)
        s = s - slopes[:, None, None] * dist[None]
        allowed = _mask_matrix(lq, lk, "bottom_right", None)
        s = np.where(allowed, s, -np.inf)
        with np.errstate(invalid="ignore"):
            p = np.exp(s - s.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
        out = np.einsum("hij,hjd->hid", p, vv).astype(np.float32)
        out[:, ~allowed.any(1), :] = 0.0
        return out

    def bf16_core(q, k, v):
        return _library_attention(_bf16(q), _bf16(k), _bf16(v), **{**base, "causal": "top_left"}).astype(np.float32)

    def per_head_scale(q, k, v):
        q = np.asarray(q, np.float32)
        scales = np.float32(default_scale(8)) * (1 + np.arange(q.shape[0], dtype=np.float32) * np.float32(0.1))
        return _library_attention(q * scales[:, None, None], k, v, **{**base, "scale": 1.0})

    def fp16_core(q, k, v):
        q16, k16, v16 = (np.asarray(x, np.float32).astype(np.float16) for x in (q, k, v))
        s = np.einsum("hid,hjd->hij", q16, k16) * np.float16(default_scale(q16.shape[2]))
        allowed = _mask_matrix(q16.shape[1], k16.shape[1], "top_left", None)
        s = np.where(allowed, s, np.float16(-np.inf))
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        return np.einsum("hij,hjd->hid", p, v16).astype(np.float32)

    def dilated(q, k, v):
        q = np.asarray(q, np.float32)
        lq, lk = q.shape[1], np.asarray(k).shape[1]
        rows = np.arange(lq)[:, None] + lk - lq
        cols = np.arange(lk)[None, :]
        allowed = (cols <= rows) & ((rows - cols) % 2 == 0)
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        s = np.einsum("hid,hjd->hij", q, kk) * np.float32(default_scale(q.shape[2]))
        s = np.where(allowed, s, -np.inf)
        with np.errstate(invalid="ignore"):
            p = np.exp(s - s.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
        out = np.einsum("hij,hjd->hid", p, vv).astype(np.float32)
        out[:, ~allowed.any(1), :] = 0.0
        return out

    def length_scaled(q, k, v):
        lk = np.asarray(k).shape[1]
        scale = default_scale(8) * math.log(max(lk, 2)) / math.log(8)
        return _library_attention(q, k, v, **{**base, "scale": scale})

    def logit_cross_head(q, k, v):
        q = np.asarray(q, np.float32)
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        mixed = kk + np.float32(0.2) * np.roll(kk, 1, axis=0)
        s = np.einsum("hid,hjd->hij", q, mixed) * np.float32(default_scale(q.shape[2]))
        allowed = _mask_matrix(q.shape[1], kk.shape[1], "top_left", None)
        s = np.where(allowed, s, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        return np.einsum("hij,hjd->hid", p, vv).astype(np.float32)

    def symmetric_window(q, k, v):
        q = np.asarray(q, np.float32)
        lq, lk = q.shape[1], np.asarray(k).shape[1]
        rows = np.arange(lq)[:, None] + lk - lq
        cols = np.arange(lk)[None, :]
        allowed = np.abs(cols - rows) <= 2
        kk = np.repeat(np.asarray(k, np.float32), q.shape[0] // k.shape[0], axis=0)
        vv = np.repeat(np.asarray(v, np.float32), q.shape[0] // v.shape[0], axis=0)
        s = np.einsum("hid,hjd->hij", q, kk) * np.float32(default_scale(q.shape[2]))
        s = np.where(allowed, s, -np.inf)
        with np.errstate(invalid="ignore"):
            p = np.exp(s - s.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
        out = np.einsum("hij,hjd->hid", p, vv).astype(np.float32)
        out[:, ~allowed.any(1), :] = 0.0
        return out

    return [
        DevTarget("neg_logit_cross_head", False, 4, 4, 8, logit_cross_head, None,
                  "keys of the neighbouring kv head leak into the logits (invisible at q=0)"),
        DevTarget("neg_symmetric_window", False, 2, 2, 8, symmetric_window, None,
                  "FlashAttention-style (2, 2) non-causal window: outside the causal-window family"),
        DevTarget("neg_cross_head", False, 4, 2, 8, cross_head, None, "15% of the next head's output leaks in"),
        DevTarget("neg_sigmoid_norm", False, 4, 4, 8, sigmoid_norm, None, "sigmoid weights, no softmax normalisation"),
        DevTarget("neg_dropout", False, 4, 4, 8, dropout, None, "dropout p=0.1, fresh mask per call"),
        DevTarget("neg_alibi", False, 4, 4, 8, alibi, None, "ALiBi position bias"),
        DevTarget("neg_bf16_core", False, 4, 4, 8, bf16_core, None, "inputs rounded to bfloat16"),
        DevTarget("neg_per_head_scale", False, 4, 4, 8, per_head_scale, None, "each head has its own scale"),
        DevTarget("neg_fp16_core", False, 2, 2, 8, fp16_core, None, "whole computation in float16"),
        DevTarget("neg_dilated_mask", False, 2, 2, 8, dilated, None, "causal mask that keeps every second key"),
        DevTarget("neg_length_scaled", False, 2, 2, 8, length_scaled, None, "scale grows with log(Lk)"),
    ]


def all_targets() -> list[DevTarget]:
    return positives() + negatives()

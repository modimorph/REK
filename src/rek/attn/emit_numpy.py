"""Emits a standalone NumPy module with run(q, k, v) for one identified AttnSpec, and loads such a module in memory."""

from __future__ import annotations

import types

TEMPLATE = '''"""Standalone attention kernel emitted by REK T8 for one identified spec: {label}."""

import numpy as np

HEADS_Q = {heads_q}
HEADS_KV = {heads_kv}
HEAD_DIM = {head_dim}
SCALE = {scale!r}
SOFTCAP = {softcap!r}
CAUSAL = {causal!r}
WINDOW = {window!r}
EMPTY_ROWS = {empty_rows!r}
HEAD_MAP = {head_map!r}


def visible_mask(lq, lk):
    rows = np.arange(lq)[:, None]
    cols = np.arange(lk)[None, :]
    if CAUSAL == "none":
        return np.ones((lq, lk), dtype=bool)
    last = rows + (lk - lq if CAUSAL == "bottom_right" else 0)
    keep = cols <= last
    if WINDOW is not None:
        keep &= cols >= last - WINDOW + 1
    return keep


def run(q, k, v, dtype=np.float32):
    q = np.asarray(q, dtype=dtype)
    k = np.asarray(k, dtype=dtype)
    v = np.asarray(v, dtype=dtype)
    if q.shape[0] != HEADS_Q or k.shape[0] != HEADS_KV or v.shape[0] != HEADS_KV:
        raise ValueError("head counts do not match the identified spec")
    lq, lk = q.shape[1], k.shape[1]
    index = np.asarray(HEAD_MAP, dtype=np.intp)
    kh = k[index]
    vh = v[index]
    scores = np.matmul(q, np.swapaxes(kh, 1, 2)) * dtype(SCALE)
    if SOFTCAP is not None:
        scores = dtype(SOFTCAP) * np.tanh(scores / dtype(SOFTCAP))
    keep = visible_mask(lq, lk)
    empty = ~keep.any(axis=1)
    scores = np.where(keep[None], scores, -np.inf)
    top = np.where(empty[None, :, None], 0, scores.max(axis=2, keepdims=True, initial=-np.inf))
    expd = np.where(keep[None], np.exp(scores - top), 0)
    denom = np.where(empty[None, :, None], 1, expd.sum(axis=2, keepdims=True))
    out = np.matmul(expd / denom, vh)
    if empty.any():
        if EMPTY_ROWS == "nan":
            out[:, empty, :] = np.nan
        elif EMPTY_ROWS == "zero":
            out[:, empty, :] = 0
        else:
            out[:, empty, :] = vh.mean(axis=1)[:, None, :]
    return out.astype(np.float32) if dtype == np.float32 else out
'''


def emit_numpy_source(spec) -> str:
    from .spec import head_map_label

    return TEMPLATE.format(
        label=f"{head_map_label(spec.head_map, spec.heads_kv)}, causal={spec.causal}, window={spec.window}, softcap={spec.softcap}",
        heads_q=spec.heads_q,
        heads_kv=spec.heads_kv,
        head_dim=spec.head_dim,
        scale=float(spec.scale),
        softcap=None if spec.softcap is None else float(spec.softcap),
        causal=spec.causal,
        window=spec.window,
        empty_rows=spec.empty_rows,
        head_map=tuple(int(g) for g in spec.head_map),
    )


def load_numpy_module(spec, name: str = "rek_attn_emitted") -> types.ModuleType:
    module = types.ModuleType(name)
    exec(compile(emit_numpy_source(spec), f"<{name}>", "exec"), module.__dict__)
    return module

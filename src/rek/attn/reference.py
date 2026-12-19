"""Independent float64 scalar-loop reference for every attention variant in AttnSpec; shares no code with the identifier or the emitter."""

from __future__ import annotations

import math

import numpy as np


def _key_is_visible(causal: str, window, i: int, j: int, lq: int, lk: int) -> bool:
    if causal == "none":
        return True
    last = i if causal == "top_left" else i + lk - lq
    if j > last:
        return False
    if window is not None and j < last - window + 1:
        return False
    return True


def _logit(qrow, krow, scale: float, softcap) -> float:
    acc = 0.0
    for c in range(len(qrow)):
        acc += float(qrow[c]) * float(krow[c])
    x = acc * scale
    if softcap is not None:
        x = softcap * math.tanh(x / softcap)
    return x


def reference_attention(spec, q, k, v) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    heads_q, lq, _ = q.shape
    _, lk, dv = v.shape
    out = np.zeros((heads_q, lq, dv), dtype=np.float64)
    for h in range(heads_q):
        g = spec.head_map[h]
        for i in range(lq):
            keys = [j for j in range(lk) if _key_is_visible(spec.causal, spec.window, i, j, lq, lk)]
            if not keys:
                for c in range(dv):
                    if spec.empty_rows == "nan":
                        out[h, i, c] = math.nan
                    elif spec.empty_rows == "zero":
                        out[h, i, c] = 0.0
                    else:
                        out[h, i, c] = sum(float(v[g, j, c]) for j in range(lk)) / lk
                continue
            logits = [_logit(q[h, i], k[g, j], spec.scale, spec.softcap) for j in keys]
            top = max(logits)
            weights = [math.exp(x - top) for x in logits]
            total = sum(weights)
            for c in range(dv):
                acc = 0.0
                for w, j in zip(weights, keys):
                    acc += w * float(v[g, j, c])
                out[h, i, c] = acc / total
    return out

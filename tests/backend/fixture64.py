"""Independent scalar float64 references (math.fsum per row) and seeded input classes for backend tests."""
import math

import numpy as np

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _sigmoid(v):
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    z = math.exp(v)
    return z / (1.0 + z)


def _row(family, eps, row):
    vals = [float(v) for v in row]
    n = len(vals)
    if family == "rms":
        d = math.sqrt(math.fsum(v * v for v in vals) / n + eps)
        return [v / d for v in vals]
    if family == "l2":
        d = math.sqrt(math.fsum(v * v for v in vals) + eps)
        return [v / d for v in vals]
    if family == "rms_out":
        d = math.sqrt(math.fsum(v * v for v in vals) / n) + eps
        return [v / d for v in vals]
    if family == "layer":
        m = math.fsum(vals) / n
        c = [v - m for v in vals]
        d = math.sqrt(math.fsum(v * v for v in c) / n + eps)
        return [v / d for v in c]
    if family == "softmax":
        mx = max(vals)
        e = [math.exp(v - mx) for v in vals]
        s = math.fsum(e)
        return [v / s for v in e]
    if family == "silu":
        return [v * _sigmoid(v) for v in vals]
    if family == "gelu_exact":
        return [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in vals]
    if family == "gelu_tanh":
        return [0.5 * v * (1.0 + math.tanh(SQRT_2_OVER_PI * (v + 0.044715 * v * v * v))) for v in vals]
    raise ValueError(family)


def reference(family, eps, x):
    out = np.array([_row(family, eps, r) for r in x], dtype=np.float64)
    return out.astype(np.float32)


def make_class(kind, rows, width, seed):
    rng = np.random.default_rng(seed)
    if kind == "normal":
        x = rng.standard_normal((rows, width))
    elif kind == "small":
        scale = np.exp(rng.uniform(np.log(1e-8), np.log(1e-2), size=(rows, 1)))
        x = rng.standard_normal((rows, width)) * scale
    elif kind == "near_const":
        sign = rng.choice([-1.0, 1.0], size=(rows, 1))
        mag = np.exp(rng.uniform(np.log(1e-4), np.log(1e-2), size=(rows, 1)))
        x = sign + mag * rng.uniform(-1.0, 1.0, size=(rows, width))
    elif kind == "large_alt":
        x = rng.uniform(0.0, 256.0, size=(rows, width)) * np.where(np.arange(width) % 2 == 0, 1.0, -1.0)
        if width >= 4:
            x[:, 1] = 256.0
            x[:, 3] = 256.0
    elif kind == "outlier":
        x = rng.standard_normal((rows, width)) * 0.1
        pos = rng.integers(0, width, size=rows)
        x[np.arange(rows), pos] = rng.choice([-32.0, 32.0], size=rows)
    elif kind == "zeros":
        x = np.zeros((rows, width))
        x[:, ::2] = -0.0
    elif kind == "constant":
        x = np.ones((rows, width)) * rng.choice([-1.0, 1.0], size=(rows, 1)) * rng.uniform(0.5, 4.0, size=(rows, 1))
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(x.astype(np.float32))

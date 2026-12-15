"""Vectorized float64 NumPy predictors for the eight REK v1 families, with row statistics for epsilon fitting and a final float32 rounding helper."""
from __future__ import annotations

import math

import numpy as np

from rek.contracts import ACT_FAMILIES, FAMILIES, NORM_FAMILIES

_ERF = np.frompyfunc(math.erf, 1, 1)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INSIDE_SQRT = ("rms", "layer", "l2")


def erf64(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return _ERF(z).astype(np.float64)


def as64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def round32(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).astype(np.float32).astype(np.float64)


def norm_parts(family: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = as64(x)
    width = x64.shape[-1]
    if family == "layer":
        mean = np.sum(x64, axis=-1, dtype=np.float64, keepdims=True) / width
        num = x64 - mean
        stat = np.sum(num * num, axis=-1, dtype=np.float64, keepdims=True) / width
    elif family == "rms":
        num = x64
        stat = np.sum(x64 * x64, axis=-1, dtype=np.float64, keepdims=True) / width
    elif family == "l2":
        num = x64
        stat = np.sum(x64 * x64, axis=-1, dtype=np.float64, keepdims=True)
    elif family == "rms_out":
        num = x64
        stat = np.sqrt(np.sum(x64 * x64, axis=-1, dtype=np.float64, keepdims=True) / width)
    else:
        raise ValueError(f"not a normalization family: {family}")
    return num, np.broadcast_to(stat, num.shape)


def norm_from_parts(family: str, num: np.ndarray, stat: np.ndarray, eps) -> np.ndarray:
    eps = np.asarray(eps, dtype=np.float64)
    if family in INSIDE_SQRT:
        return num / np.sqrt(stat + eps)
    return num / (stat + eps)


def softmax(x64: np.ndarray) -> np.ndarray:
    shifted = x64 - np.max(x64, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, dtype=np.float64, keepdims=True)


def silu(x64: np.ndarray) -> np.ndarray:
    out = np.empty_like(x64)
    pos = x64 >= 0
    out[pos] = x64[pos] / (1.0 + np.exp(-x64[pos]))
    ex = np.exp(x64[~pos])
    out[~pos] = x64[~pos] * ex / (1.0 + ex)
    return out


def gelu_exact(x64: np.ndarray) -> np.ndarray:
    return 0.5 * x64 * (1.0 + erf64(x64 / math.sqrt(2.0)))


def gelu_tanh(x64: np.ndarray) -> np.ndarray:
    return 0.5 * x64 * (1.0 + np.tanh(SQRT_2_OVER_PI * (x64 + 0.044715 * x64 * x64 * x64)))


_ACT = {"softmax": softmax, "silu": silu, "gelu_exact": gelu_exact, "gelu_tanh": gelu_tanh}


def predict64(family: str, x: np.ndarray, eps: float | None = None) -> np.ndarray:
    if family in NORM_FAMILIES:
        if eps is None:
            raise ValueError("normalization family needs epsilon")
        num, stat = norm_parts(family, x)
        return norm_from_parts(family, num, stat, float(eps))
    if family in ACT_FAMILIES:
        return _ACT[family](as64(x))
    raise ValueError(f"unknown family {family}")


def predict32(family: str, x: np.ndarray, eps: float | None = None) -> np.ndarray:
    return predict64(family, x, eps).astype(np.float32)


__all__ = ["FAMILIES", "erf64", "as64", "round32", "norm_parts", "norm_from_parts", "predict64", "predict32"]

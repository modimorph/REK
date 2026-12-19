"""Independent float64 references for the v1 elementwise families, written with cancellation-free formulas that differ from the emitted ones."""
from __future__ import annotations

import math

import numpy as np

_ERFC = np.frompyfunc(math.erfc, 1, 1)
_SQRT1_2 = 1.0 / math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

LIMITS = {
    "silu": {"+inf": math.inf, "-inf": -0.0},
    "gelu_exact": {"+inf": math.inf, "-inf": -0.0},
    "gelu_tanh": {"+inf": math.inf, "-inf": -0.0},
}


def _sigmoid_scaled(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return x / (1.0 + np.exp(-t))


def silu_ref(x: np.ndarray) -> np.ndarray:
    return _sigmoid_scaled(x, x)


def gelu_tanh_ref(x: np.ndarray) -> np.ndarray:
    inner = _SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)
    return _sigmoid_scaled(x, 2.0 * inner)


def gelu_exact_ref(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return 0.5 * x * _ERFC(-x * _SQRT1_2).astype(np.float64)


REFERENCES = {"silu": silu_ref, "gelu_exact": gelu_exact_ref, "gelu_tanh": gelu_tanh_ref}


def mp_reference(family: str, x: float, dps: int = 60) -> float:
    import mpmath

    with mpmath.workdps(dps):
        v = mpmath.mpf(x)
        if family == "silu":
            r = v / (1 + mpmath.exp(-v))
        elif family == "gelu_exact":
            r = v / 2 * mpmath.erfc(-v / mpmath.sqrt(2))
        elif family == "gelu_tanh":
            r = v / 2 * (1 + mpmath.tanh(mpmath.sqrt(2 / mpmath.pi) * (v + mpmath.mpf("0.044715") * v ** 3)))
        else:
            raise ValueError(family)
        return float(r)

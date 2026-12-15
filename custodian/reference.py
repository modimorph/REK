"""Independent scalar float64 reference implementations of the eight families and four controls, with one final float32 cast."""
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
GELU_C = math.sqrt(2.0 / math.pi)


def _rows(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64).tolist()


def _finish(rows):
    return np.asarray(rows, dtype=np.float64).astype(np.float32)


def _rms_row(r, epsilon):
    d = math.sqrt(math.fsum(v * v for v in r) / len(r) + epsilon)
    return [v / d for v in r]


def _layer_row(r, epsilon, gain=1.0):
    n = len(r)
    mu = math.fsum(r) / n
    c = [v - mu for v in r]
    var = math.fsum(t * t for t in c) / n
    d = math.sqrt(var + epsilon)
    return [gain * t / d for t in c]


def _l2_row(r, epsilon):
    d = math.sqrt(math.fsum(v * v for v in r) + epsilon)
    return [v / d for v in r]


def _rms_out_row(r, epsilon):
    d = math.sqrt(math.fsum(v * v for v in r) / len(r)) + epsilon
    return [v / d for v in r]


def _softmax_row(r):
    mx = max(r)
    ex = [math.exp(v - mx) for v in r]
    s = math.fsum(ex)
    return [e / s for e in ex]


def _silu(v):
    if v >= 0.0:
        return v / (1.0 + math.exp(-v))
    t = math.exp(v)
    return v * t / (1.0 + t)


def _gelu_exact(v):
    return 0.5 * v * (1.0 + math.erf(v / SQRT2))


def _gelu_tanh(v):
    return 0.5 * v * (1.0 + math.tanh(GELU_C * (v + 0.044715 * v * v * v)))


def rms(x, epsilon):
    return _finish([_rms_row(r, epsilon) for r in _rows(x)])


def layer(x, epsilon):
    return _finish([_layer_row(r, epsilon) for r in _rows(x)])


def l2(x, epsilon):
    return _finish([_l2_row(r, epsilon) for r in _rows(x)])


def rms_out(x, epsilon):
    return _finish([_rms_out_row(r, epsilon) for r in _rows(x)])


def softmax(x):
    return _finish([_softmax_row(r) for r in _rows(x)])


def silu(x):
    return _finish([[_silu(v) for v in r] for r in _rows(x)])


def gelu_exact(x):
    return _finish([[_gelu_exact(v) for v in r] for r in _rows(x)])


def gelu_tanh(x):
    return _finish([[_gelu_tanh(v) for v in r] for r in _rows(x)])


def reverse(x):
    return _finish([r[::-1] for r in _rows(x)])


def affine(x, slope, offset):
    return _finish([[slope * v + offset for v in r] for r in _rows(x)])


def square(x):
    return _finish([[v * v for v in r] for r in _rows(x)])


def gain_norm(x, gain, epsilon):
    return _finish([_layer_row(r, epsilon, gain) for r in _rows(x)])


FUNCTIONS = {
    "rms": (rms, ("epsilon",)),
    "layer": (layer, ("epsilon",)),
    "l2": (l2, ("epsilon",)),
    "rms_out": (rms_out, ("epsilon",)),
    "softmax": (softmax, ()),
    "silu": (silu, ()),
    "gelu_exact": (gelu_exact, ()),
    "gelu_tanh": (gelu_tanh, ()),
    "reverse": (reverse, ()),
    "affine": (affine, ("slope", "offset")),
    "square": (square, ()),
    "gain_norm": (gain_norm, ("gain", "epsilon")),
}

PARAM_NAMES = {name: spec[1] for name, spec in FUNCTIONS.items()}


def apply(name, params, x):
    fn, keys = FUNCTIONS[name]
    if set(params) != set(keys):
        raise ValueError("parameter set mismatch")
    return fn(x, *[params[k] for k in keys])


def apply_entry(entry, x):
    return apply(entry["name"], entry["params"], x)

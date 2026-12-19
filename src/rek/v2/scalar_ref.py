"""Independent pure-Python float64 reference for IR v2 documents, row by row with the math module, sharing no evaluation code with rek.v2.ir or the emitters."""
from __future__ import annotations

import math

INF, NAN = float("inf"), float("nan")


def _sqrt(v):
    if v != v or v < 0.0:
        return NAN
    return math.sqrt(v)


def _rsqrt(v):
    s = _sqrt(v)
    return _div(1.0, s)


def _exp(v):
    try:
        return math.exp(v)
    except OverflowError:
        return INF


def _sigmoid(v):
    if v != v:
        return NAN
    if v >= 0.0:
        return 1.0 / (1.0 + _exp(-v))
    z = _exp(v)
    return z / (1.0 + z)


def _div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return NAN
        return math.copysign(INF, a) * math.copysign(1.0, b)


def _mul(a, b):
    return a * b


UNARY = {
    "neg": lambda v: -v,
    "sqrt": _sqrt,
    "rsqrt": _rsqrt,
    "exp": _exp,
    "tanh": lambda v: NAN if v != v else math.tanh(v),
    "erf": lambda v: NAN if v != v else math.erf(v),
    "sigmoid": _sigmoid,
    "abs": abs,
    "square": lambda v: v * v,
}
BINARY = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": _mul, "div": _div}


def _rmax(row):
    if any(v != v for v in row):
        return NAN
    return max(row)


REDUCE = {"sum": math.fsum, "mean": lambda row: _div(math.fsum(row), float(len(row))) if all(abs(v) != INF for v in row) else _div(sum(row), float(len(row))), "max": _rmax}


def _fsum_safe(row):
    if any(v != v for v in row):
        return NAN
    if any(abs(v) == INF for v in row):
        return sum(row)
    return math.fsum(row)


REDUCE["sum"] = _fsum_safe


def evaluate_doc(doc: dict, inputs: dict) -> dict:
    x = [[float(v) for v in row] for row in inputs["x"]]
    rows, width = len(x), len(x[0])
    env = {"x": x}
    if "r" in inputs:
        env["r"] = [[float(v) for v in row] for row in inputs["r"]]
    for n in ("w", "b"):
        if n in inputs:
            vec = [float(v) for v in inputs[n]]
            env[n] = [vec for _ in range(rows)]
    vals = []
    for rec in doc["nodes"]:
        op = rec["op"]
        if op == "input":
            vals.append(env[rec["name"]])
        elif op == "const":
            c = float(rec["value"])
            vals.append([[c] * width for _ in range(rows)])
        elif op in UNARY:
            f = UNARY[op]
            vals.append([[f(v) for v in row] for row in vals[rec["args"][0]]])
        elif op in BINARY:
            f = BINARY[op]
            a, b = vals[rec["args"][0]], vals[rec["args"][1]]
            vals.append([[f(p, q) for p, q in zip(ra, rb)] for ra, rb in zip(a, b)])
        elif op in REDUCE:
            f = REDUCE[op]
            vals.append([[f(row)] * width for row in vals[rec["args"][0]]])
        else:
            raise ValueError("unknown op " + op)
    return {k: vals[i] for k, i in doc["outputs"].items()}

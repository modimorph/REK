"""Independent float64 scalar reference for the public v2 grammar: evaluates a node list row by row with Python floats and IEEE edge cases spelled out."""
from __future__ import annotations

import math

UNARY = ("neg", "sqrt", "rsqrt", "exp", "tanh", "erf", "sigmoid", "abs", "square")
BINARY = ("add", "sub", "mul", "div")
REDUCE = ("sum", "mean", "max")
LEAVES = ("in", "const")
ROW_INPUTS = ("x", "r")
VEC_INPUTS = ("w", "b")
MAX_DEPTH = 6
MAX_NODES = 12


def _is_nan(v):
    return v != v


def f_div(a, b):
    if b == 0.0:
        if a == 0.0 or _is_nan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def f_sqrt(a):
    if _is_nan(a) or a < 0:
        return math.nan
    return math.sqrt(a)


def f_rsqrt(a):
    if _is_nan(a) or a < 0:
        return math.nan
    if a == 0.0:
        return math.inf
    if a == math.inf:
        return 0.0
    return 1.0 / math.sqrt(a)


def f_exp(a):
    if _is_nan(a):
        return a
    if a > 709.0:
        try:
            return math.exp(a)
        except OverflowError:
            return math.inf
    return math.exp(a)


def f_sigmoid(a):
    if _is_nan(a):
        return a
    if a >= 0:
        return 1.0 / (1.0 + f_exp(-a))
    e = f_exp(a)
    return e / (1.0 + e)


def f_mul(a, b):
    return a * b


def f_add(a, b):
    return a + b


def f_sub(a, b):
    return a - b


UNARY_FN = {
    "neg": lambda a: -a,
    "sqrt": f_sqrt,
    "rsqrt": f_rsqrt,
    "exp": f_exp,
    "tanh": lambda a: a if _is_nan(a) else math.tanh(a),
    "erf": lambda a: a if _is_nan(a) else math.erf(a),
    "sigmoid": f_sigmoid,
    "abs": abs,
    "square": lambda a: a * a,
}
BINARY_FN = {"add": f_add, "sub": f_sub, "mul": f_mul, "div": f_div}


def r_sum(v):
    if any(_is_nan(t) for t in v):
        return math.nan
    has_pos = any(t == math.inf for t in v)
    has_neg = any(t == -math.inf for t in v)
    if has_pos and has_neg:
        return math.nan
    if has_pos:
        return math.inf
    if has_neg:
        return -math.inf
    return math.fsum(v)


def r_max(v):
    if any(_is_nan(t) for t in v):
        return math.nan
    return max(v)


REDUCE_FN = {"sum": r_sum, "mean": lambda v: r_sum(v) / len(v), "max": r_max}


def _lift(fn, *args):
    width = None
    for a in args:
        if isinstance(a, list):
            width = len(a)
    if width is None:
        return fn(*args)
    cols = [a if isinstance(a, list) else [a] * width for a in args]
    return [fn(*vals) for vals in zip(*cols)]


def eval_row(nodes, row_inputs, ext=None, ctx=None):
    vals = []
    for node in nodes:
        op = node["op"]
        if op == "in":
            v = row_inputs[node["name"]]
        elif op == "const":
            v = float(node["value"])
        elif op in UNARY_FN:
            v = _lift(UNARY_FN[op], vals[node["args"][0]])
        elif op in BINARY_FN:
            v = _lift(BINARY_FN[op], vals[node["args"][0]], vals[node["args"][1]])
        elif op in REDUCE_FN:
            a = vals[node["args"][0]]
            v = REDUCE_FN[op](a if isinstance(a, list) else [a])
        elif ext is not None and op in ext:
            v = ext[op]([vals[i] for i in node.get("args", [])], node, ctx)
        else:
            raise KeyError("unknown op")
        vals.append(v)
    return vals


def evaluate(spec, inputs, ext=None, ctx=None):
    rows = len(inputs["x"])
    width = len(inputs["x"][0])
    out_map = spec["outputs"]
    result = {name: [] for name in out_map}
    for i in range(rows):
        row_inputs = {}
        for name in spec["inputs"]:
            row_inputs[name] = list(inputs[name][i]) if name in ROW_INPUTS else list(inputs[name])
        vals = eval_row(spec["nodes"], row_inputs, ext, ctx)
        for name, idx in out_map.items():
            v = vals[idx]
            result[name].append(list(v) if isinstance(v, list) else [v] * width)
    return result


def grammar_stats(spec):
    depth = []
    ops = 0
    for node in spec["nodes"]:
        op = node["op"]
        if op in LEAVES:
            depth.append(0)
            if op == "const":
                ops += 1
            continue
        ops += 1
        depth.append(1 + max(depth[i] for i in node["args"]))
    return {"nodes": ops, "depth": max(depth[i] for i in spec["outputs"].values())}


def in_grammar(spec):
    allowed = set(UNARY) | set(BINARY) | set(REDUCE) | set(LEAVES)
    if any(n["op"] not in allowed for n in spec["nodes"]):
        return False
    if set(spec["outputs"]) not in ({"out"}, {"out", "residual"}):
        return False
    st = grammar_stats(spec)
    return st["nodes"] <= MAX_NODES and st["depth"] <= MAX_DEPTH

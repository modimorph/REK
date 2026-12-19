"""Test helper: renders a v2 grammar node list as a standalone NumPy module with run(**inputs) for judge feasibility and decoy tests."""

NP_UNARY = {
    "neg": "(-{0})", "sqrt": "np.sqrt({0})", "rsqrt": "(1.0 / np.sqrt({0}))", "exp": "np.exp({0})",
    "tanh": "np.tanh({0})", "erf": "_erf({0})", "sigmoid": "_sigmoid({0})", "abs": "np.abs({0})", "square": "({0} * {0})",
}
NP_BINARY = {"add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})", "div": "({0} / {1})"}
NP_REDUCE = {"sum": "np.sum({0}, axis=-1, keepdims=True)", "mean": "np.mean({0}, axis=-1, keepdims=True)",
             "max": "np.max({0}, axis=-1, keepdims=True)"}

HEADER = '''import math
import numpy as np

_verf = np.vectorize(math.erf, otypes=[np.float64])


def _erf(a):
    return _verf(a).astype(a.dtype) if isinstance(a, np.ndarray) else math.erf(a)


def _sigmoid(a):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-a))

'''


def render(spec, dtype="float64"):
    lines = [HEADER, "def run(**inputs):", "    with np.errstate(all='ignore'):"]
    for k, node in enumerate(spec["nodes"]):
        op = node["op"]
        if op == "in":
            expr = f"inputs[{node['name']!r}].astype(np.{dtype})"
        elif op == "const":
            expr = f"np.{dtype}({node['value']!r})"
        elif op in NP_UNARY:
            expr = NP_UNARY[op].format(f"v{node['args'][0]}")
        elif op in NP_BINARY:
            expr = NP_BINARY[op].format(f"v{node['args'][0]}", f"v{node['args'][1]}")
        else:
            expr = NP_REDUCE[op].format(f"v{node['args'][0]}")
        lines.append(f"        v{k} = {expr}")
    lines.append("        shape = inputs['x'].shape")
    outs = ", ".join(f"{name!r}: np.broadcast_to(v{idx}, shape).astype(np.float32)" for name, idx in spec["outputs"].items())
    lines.append(f"        return {{{outs}}}")
    return "\n".join(lines) + "\n"

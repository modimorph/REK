"""REK IR v2: a typed, hash-consed expression DAG over the public row-wise grammar, with shape inference, structural canonicalization, float64 evaluation and canonical text."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from rek.contracts import canonical_json

IR_SCHEMA = "rek.ir/2"
SEMANTICS = "float64-row-v2"
INPUT_NAMES = ("x", "r", "w", "b")
INPUT_KIND = {"x": "mat", "r": "mat", "w": "vec", "b": "vec"}
BINARY = ("add", "sub", "mul", "div")
COMMUTATIVE = ("add", "mul")
UNARY = ("neg", "sqrt", "rsqrt", "exp", "tanh", "erf", "sigmoid", "abs", "square")
REDUCE = ("sum", "mean", "max")
OPS = BINARY + UNARY + REDUCE + ("input", "const")
MAX_NODES = 12
MAX_DEPTH = 6
SOLVER_MAX_DEPTH = 10
OUTPUT_NAMES = ("out", "residual")


class IRError(ValueError):
    pass


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple = ()
    name: str | None = None
    value: float | None = None
    kind: str = field(default="mat", compare=False, hash=False)

    def key(self) -> tuple:
        return (self.op, self.args, self.name, None if self.value is None else float(self.value).hex())


_BCAST = {
    frozenset(["mat"]): "mat",
    frozenset(["mat", "col"]): "mat",
    frozenset(["mat", "vec"]): "mat",
    frozenset(["mat", "scalar"]): "mat",
    frozenset(["col", "vec"]): "mat",
    frozenset(["col"]): "col",
    frozenset(["col", "scalar"]): "col",
    frozenset(["vec"]): "vec",
    frozenset(["vec", "scalar"]): "vec",
    frozenset(["scalar"]): "scalar",
}
_REDUCED = {"mat": "col", "vec": "scalar"}


def broadcast_kind(a: str, b: str) -> str:
    return _BCAST[frozenset([a, b])]


def _order_key(n: Node) -> tuple:
    return (n.op, n.name or "", -1.0 if n.value is None else n.value)


class Graph:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self._index: dict[tuple, int] = {}

    def _add(self, node: Node) -> int:
        k = node.key()
        if k in self._index:
            return self._index[k]
        self.nodes.append(node)
        self._index[k] = len(self.nodes) - 1
        return len(self.nodes) - 1

    def input(self, name: str) -> int:
        if name not in INPUT_NAMES:
            raise IRError("unknown input")
        return self._add(Node("input", (), name, None, INPUT_KIND[name]))

    def const(self, value: float) -> int:
        v = float(value)
        if not math.isfinite(v) or isinstance(value, bool):
            raise IRError("constant must be a finite float")
        return self._add(Node("const", (), None, v, "scalar"))

    def unary(self, op: str, a: int) -> int:
        if op not in UNARY:
            raise IRError("unknown unary op")
        na = self.nodes[a]
        if op == "neg" and na.op == "neg":
            return na.args[0]
        if na.op == "const":
            return self.const(float(eval_unary(op, np.float64(na.value))))
        return self._add(Node(op, (a,), None, None, na.kind))

    def reduce(self, op: str, a: int) -> int:
        if op not in REDUCE:
            raise IRError("unknown reduction")
        kind = self.nodes[a].kind
        if kind not in _REDUCED:
            raise IRError("reduction needs a row or vector operand")
        return self._add(Node(op, (a,), None, None, _REDUCED[kind]))

    def binary(self, op: str, a: int, b: int) -> int:
        if op not in BINARY:
            raise IRError("unknown binary op")
        na, nb = self.nodes[a], self.nodes[b]
        kind = broadcast_kind(na.kind, nb.kind)
        if na.op == "const" and nb.op == "const":
            return self.const(float(eval_binary(op, np.float64(na.value), np.float64(nb.value))))
        if op in ("mul", "div") and nb.op == "const" and nb.value == 1.0 and kind == na.kind:
            return a
        if op == "mul" and na.op == "const" and na.value == 1.0 and kind == nb.kind:
            return b
        if op in COMMUTATIVE and self.canon(a) > self.canon(b):
            a, b = b, a
        return self._add(Node(op, (a, b), None, None, kind))

    def canon(self, i: int) -> str:
        return to_text(self, i)


def eval_unary(op: str, v):
    with np.errstate(all="ignore"):
        if op == "neg":
            return -v
        if op == "sqrt":
            return np.sqrt(v)
        if op == "rsqrt":
            return 1.0 / np.sqrt(v)
        if op == "exp":
            return np.exp(v)
        if op == "tanh":
            return np.tanh(v)
        if op == "erf":
            return _erf(v)
        if op == "sigmoid":
            return _sigmoid(v)
        if op == "abs":
            return np.abs(v)
        if op == "square":
            return v * v
    raise IRError("unknown unary op")


def eval_binary(op: str, a, b):
    with np.errstate(all="ignore"):
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b
    raise IRError("unknown binary op")


def eval_reduce(op: str, v, kind: str):
    axis = -1
    if op == "sum":
        out = np.sum(v, axis=axis, keepdims=True)
    elif op == "mean":
        out = np.mean(v, axis=axis, keepdims=True)
    else:
        out = np.max(v, axis=axis, keepdims=True)
    return out if kind == "mat" else out.reshape(())


_ERF = np.frompyfunc(math.erf, 1, 1)
_ERF_STATE: dict = {}


def erf_math(v):
    return np.asarray(_ERF(np.asarray(v, dtype=np.float64)), dtype=np.float64)


def _resolve_erf():
    if "fn" not in _ERF_STATE:
        try:
            from scipy.special import erf as native
        except Exception:
            _ERF_STATE["fn"], _ERF_STATE["name"] = erf_math, "math.erf"
        else:
            _ERF_STATE["fn"] = lambda v: np.asarray(native(np.asarray(v, dtype=np.float64)), dtype=np.float64)
            _ERF_STATE["name"] = "scipy.special.erf"
    return _ERF_STATE


def erf_backend() -> str:
    return _resolve_erf()["name"]


def _erf(v):
    return _resolve_erf()["fn"](v)


def _sigmoid(v):
    v = np.asarray(v, dtype=np.float64)
    z = np.exp(-np.abs(v))
    return np.where(v >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def evaluate(g: Graph, roots: dict[str, int], inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    vals: dict[int, np.ndarray] = {}
    need = _reachable(g, roots.values())
    for i in sorted(need):
        n = g.nodes[i]
        if n.op == "input":
            arr = np.asarray(inputs[n.name], dtype=np.float64)
            vals[i] = arr
        elif n.op == "const":
            vals[i] = np.float64(n.value)
        elif n.op in UNARY:
            vals[i] = eval_unary(n.op, vals[n.args[0]])
        elif n.op in REDUCE:
            vals[i] = eval_reduce(n.op, vals[n.args[0]], g.nodes[n.args[0]].kind)
        else:
            vals[i] = eval_binary(n.op, vals[n.args[0]], vals[n.args[1]])
    shape = np.asarray(inputs["x"]).shape
    return {k: np.broadcast_to(vals[v], shape).astype(np.float64) for k, v in roots.items()}


def _reachable(g: Graph, roots) -> set[int]:
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        stack.extend(g.nodes[i].args)
    return seen


def to_text(g: Graph, i: int) -> str:
    n = g.nodes[i]
    if n.op == "input":
        return n.name
    if n.op == "const":
        return repr(float(n.value))
    return n.op + "(" + ",".join(to_text(g, a) for a in n.args) + ")"


def op_count(g: Graph, roots) -> int:
    return sum(1 for i in _reachable(g, roots) if g.nodes[i].op not in ("input", "const"))


def depth(g: Graph, i: int) -> int:
    n = g.nodes[i]
    if not n.args:
        return 0
    return 1 + max(depth(g, a) for a in n.args)


def infer_shapes(g: Graph, roots: dict[str, int], rows: int, width: int) -> dict[int, tuple]:
    dims = {"mat": (rows, width), "col": (rows, 1), "vec": (width,), "scalar": ()}
    return {i: dims[g.nodes[i].kind] for i in _reachable(g, roots.values())}


def validate(g: Graph, roots: dict[str, int], inputs: tuple[str, ...], max_nodes: int = MAX_NODES, max_depth: int = SOLVER_MAX_DEPTH) -> None:
    if "out" not in roots or set(roots) - set(OUTPUT_NAMES):
        raise IRError("outputs must be out or (out, residual)")
    for k, i in roots.items():
        if g.nodes[i].kind != "mat":
            raise IRError(f"output {k} must have shape [rows, width]")
    for i in _reachable(g, roots.values()):
        n = g.nodes[i]
        if n.op == "input" and n.name not in inputs:
            raise IRError("expression uses an input outside the contract")
    if op_count(g, roots.values()) > max_nodes:
        raise IRError("too many nodes")
    if max(depth(g, i) for i in roots.values()) > max_depth:
        raise IRError("too deep")


def to_json(g: Graph, roots: dict[str, int], inputs: tuple[str, ...]) -> dict:
    keep = sorted(_reachable(g, roots.values()))
    remap = {old: new for new, old in enumerate(keep)}
    nodes = []
    for old in keep:
        n = g.nodes[old]
        rec: dict = {"op": n.op}
        if n.op == "input":
            rec["name"] = n.name
        elif n.op == "const":
            rec["value"] = float(n.value)
        else:
            rec["args"] = [remap[a] for a in n.args]
        nodes.append(rec)
    return {"schema": IR_SCHEMA, "semantics": SEMANTICS, "inputs": list(inputs), "nodes": nodes, "outputs": {k: remap[v] for k, v in sorted(roots.items())}}


def from_json(doc: dict) -> tuple[Graph, dict[str, int], tuple[str, ...]]:
    if not isinstance(doc, dict) or set(doc) != {"schema", "semantics", "inputs", "nodes", "outputs"}:
        raise IRError("bad IR document")
    if doc["schema"] != IR_SCHEMA or doc["semantics"] != SEMANTICS:
        raise IRError("bad IR schema")
    inputs = tuple(doc["inputs"])
    if not set(inputs) <= set(INPUT_NAMES) or "x" not in inputs:
        raise IRError("bad inputs")
    g = Graph()
    ids: list[int] = []
    for rec in doc["nodes"]:
        op = rec.get("op")
        if op == "input":
            ids.append(g.input(rec["name"]))
        elif op == "const":
            if type(rec.get("value")) is not float:
                raise IRError("constant must be a float")
            ids.append(g.const(rec["value"]))
        else:
            args = [ids[a] for a in rec["args"]]
            if op in UNARY:
                ids.append(g.unary(op, *args))
            elif op in REDUCE:
                ids.append(g.reduce(op, *args))
            elif op in BINARY:
                ids.append(g.binary(op, *args))
            else:
                raise IRError("unknown op")
    roots = {k: ids[v] for k, v in doc["outputs"].items()}
    validate(g, roots, inputs)
    return g, roots, inputs


def expression_text(g: Graph, roots: dict[str, int]) -> str:
    if set(roots) == {"out"}:
        return to_text(g, roots["out"])
    return "; ".join(f"{k}={to_text(g, roots[k])}" for k in OUTPUT_NAMES if k in roots)


def ir_digest(doc: dict) -> str:
    return hashlib.sha256(canonical_json(doc)).hexdigest()

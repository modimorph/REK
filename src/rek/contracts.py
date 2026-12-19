"""REK v1 shared contracts: canonical JSON, digests, tensor contract, IR schema, tolerances, statuses and the oracle wire protocol."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

IR_SCHEMA = "rek.ir/1"
PROTO_REV = "rek.proto/1"
PREDICTION_SCHEMA = "rek.prediction/1"
SEMANTICS = "population-row-v1"
SERIALIZER_VERSION = "rek.json/1"
INTERFACE_VERSION = "rek.iface/1"

MIN_ROWS, MAX_ROWS = 1, 64
MIN_WIDTH, MAX_WIDTH = 1, 4096
ABS_BOUND = 4096.0
MAX_HEADER_BYTES = 8 * 1024
MAX_TENSOR_BYTES = 1024 * 1024

QUERY_CAP = 16
ELEMENT_CAP = 65536
SOLVER_SECONDS_CAP = 30.0

EPS_MIN, EPS_MAX = 1e-7, 1e-3

NORM_FAMILIES = ("rms", "layer", "l2", "rms_out")
ACT_FAMILIES = ("softmax", "silu", "gelu_exact", "gelu_tanh")
FAMILIES = NORM_FAMILIES + ACT_FAMILIES
FAMILY_ALIASES = {
    "rmsnorm": "rms",
    "layernorm": "layer",
    "layer_norm": "layer",
    "l2norm": "l2",
    "l2_norm": "l2",
    "rms_outside": "rms_out",
    "swish": "silu",
    "gelu": "gelu_exact",
    "gelu_erf": "gelu_exact",
    "gelu_approx": "gelu_tanh",
}

TOLERANCES = {
    "fit": (2e-6, 2e-5),
    "cpu": (2e-6, 2e-5),
    "gpu": (2e-5, 2e-4),
}

PRED_STATUSES = ("identified", "abstained", "ambiguous", "timeout", "invalid_response", "internal_error")
FAILURE_CLASSES = (
    "wrong_family",
    "wrong_parameter",
    "numeric_mismatch",
    "unsupported",
    "compile_error",
    "runtime_error",
    "timeout",
    "resource_limit",
    "integrity_error",
)

EXIT_OK = 0
EXIT_CONTRACT = 2
EXIT_BACKEND_UNAVAILABLE = 3
EXIT_VERIFY_FAILED = 4
EXIT_BUDGET = 5
EXIT_INTEGRITY = 6
EXIT_NEEDS_PRIVATE = 7


class ContractError(ValueError):
    exit_code = EXIT_CONTRACT


class IntegrityError(RuntimeError):
    exit_code = EXIT_INTEGRITY


class BudgetError(RuntimeError):
    exit_code = EXIT_BUDGET


def _reject_constant(name: str) -> Any:
    raise ContractError(f"nonfinite JSON constant {name}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ContractError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def loads_strict(data: bytes | str) -> Any:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)


def _check_finite(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ContractError("nonfinite float in record")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ContractError("non-string key")
            _check_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_finite(v)


def canonical_json(obj: Any) -> bytes:
    _check_finite(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def framed_digest(kind: str, parts: Iterable[bytes]) -> str:
    h = hashlib.sha256()
    kb = kind.encode("utf-8")
    h.update(struct.pack(">Q", len(kb)))
    h.update(kb)
    for p in parts:
        h.update(struct.pack(">Q", len(p)))
        h.update(p)
    return h.hexdigest()


def record_digest(kind: str, record: dict, exclude: str = "digest") -> str:
    body = {k: v for k, v in record.items() if k != exclude}
    return framed_digest(kind, [SERIALIZER_VERSION.encode(), canonical_json(body)])


@dataclass(frozen=True)
class TensorContract:
    dtype: str = "float32"
    rank: int = 2
    layout: str = "C"
    min_rows: int = MIN_ROWS
    max_rows: int = MAX_ROWS
    min_width: int = MIN_WIDTH
    max_width: int = MAX_WIDTH
    abs_bound: float = ABS_BOUND
    axis: int = -1
    output: str = "same-shape-float32"

    def to_json(self) -> dict:
        return {
            "dtype": self.dtype,
            "rank": self.rank,
            "layout": self.layout,
            "rows": [self.min_rows, self.max_rows],
            "width": [self.min_width, self.max_width],
            "abs_bound": self.abs_bound,
            "axis": self.axis,
            "output": self.output,
        }


CONTRACT = TensorContract()


def checked_byte_count(shape: Any) -> int:
    if not isinstance(shape, list) or len(shape) != 2:
        raise ContractError("shape must be [rows,width]")
    rows, width = shape
    for v in (rows, width):
        if type(v) is not int:
            raise ContractError("shape entries must be int")
    if not (MIN_ROWS <= rows <= MAX_ROWS and MIN_WIDTH <= width <= MAX_WIDTH):
        raise ContractError("shape outside contract")
    n = rows * width
    if n > MAX_TENSOR_BYTES // 4:
        raise ContractError("tensor too large")
    return n * 4


def validate_matrix(x: Any) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise ContractError("input must be a numpy array")
    if x.dtype != np.dtype("<f4"):
        raise ContractError("dtype must be little-endian float32")
    if x.ndim != 2:
        raise ContractError("rank must be 2")
    if not x.flags["C_CONTIGUOUS"]:
        raise ContractError("layout must be C-contiguous")
    checked_byte_count([int(x.shape[0]), int(x.shape[1])])
    if not np.all(np.isfinite(x)):
        raise ContractError("nonfinite values")
    if np.any(np.abs(x) > ABS_BOUND):
        raise ContractError("values exceed abs bound")
    return x


def matrix_to_bytes(x: np.ndarray) -> bytes:
    return validate_matrix(x).tobytes(order="C")


def matrix_from_bytes(payload: bytes, shape: list, digest: str | None = None) -> np.ndarray:
    n = checked_byte_count(shape)
    if len(payload) != n:
        raise ContractError("byte count mismatch")
    if digest is not None and sha256_hex(payload) != digest:
        raise ContractError("digest mismatch")
    x = np.frombuffer(payload, dtype="<f4").reshape(shape[0], shape[1]).copy()
    return validate_matrix(x)


def canonical_family(name: Any) -> str:
    if not isinstance(name, str):
        raise ContractError("family must be a string")
    key = name.strip().lower()
    key = FAMILY_ALIASES.get(key, key)
    if key not in FAMILIES:
        raise ContractError(f"unknown family {name!r}")
    return key


def make_ir(family: str, epsilon: float | None = None) -> dict:
    fam = canonical_family(family)
    params = {} if epsilon is None else {"epsilon": epsilon}
    return validate_ir({
        "schema": IR_SCHEMA,
        "family": fam,
        "axis": -1,
        "input": {"dtype": "float32", "rank": 2, "layout": "C"},
        "parameters": params,
        "output": {"dtype": "float32", "shape": "same"},
        "semantics": SEMANTICS,
    })


_IR_KEYS = {"schema", "family", "axis", "input", "parameters", "output", "semantics"}


def _exact_spec(spec: Any, want: dict) -> bool:
    return isinstance(spec, dict) and set(spec) == set(want) and all(type(spec[k]) is type(v) and spec[k] == v for k, v in want.items())


def validate_ir(ir: Any) -> dict:
    if not isinstance(ir, dict):
        raise ContractError("IR must be an object")
    if set(ir) != _IR_KEYS:
        raise ContractError(f"IR keys must be exactly {sorted(_IR_KEYS)}")
    if ir["schema"] != IR_SCHEMA:
        raise ContractError("unknown IR schema")
    fam = canonical_family(ir["family"])
    if type(ir["axis"]) is not int or ir["axis"] != -1:
        raise ContractError("axis must be -1")
    if not _exact_spec(ir["input"], {"dtype": "float32", "rank": 2, "layout": "C"}):
        raise ContractError("unsupported input spec")
    if not _exact_spec(ir["output"], {"dtype": "float32", "shape": "same"}):
        raise ContractError("unsupported output spec")
    if ir["semantics"] != SEMANTICS:
        raise ContractError("unknown semantics")
    params = ir["parameters"]
    if not isinstance(params, dict):
        raise ContractError("parameters must be an object")
    if fam in NORM_FAMILIES:
        if set(params) != {"epsilon"}:
            raise ContractError("normalization families need exactly epsilon")
        eps = params["epsilon"]
        if type(eps) is not float or not math.isfinite(eps) or not (EPS_MIN <= eps <= EPS_MAX):
            raise ContractError("epsilon must be a finite float within protocol bounds")
    elif params:
        raise ContractError("activation families take no parameters")
    out = dict(ir)
    out["family"] = fam
    return loads_strict(canonical_json(out))


def ir_digest(ir: dict) -> str:
    return framed_digest("rek.ir", [canonical_json(validate_ir(ir))])


def compare(expected: np.ndarray, actual: Any, path: str) -> dict:
    atol, rtol = TOLERANCES[path]
    res: dict = {"path": path, "atol": atol, "rtol": rtol, "pass": False}
    if not isinstance(actual, np.ndarray):
        res["reason"] = "not_an_array"
        return res
    if actual.shape != expected.shape:
        res["reason"] = "shape_mismatch"
        return res
    if actual.dtype != np.float32:
        res["reason"] = "dtype_mismatch"
        return res
    a = actual.astype(np.float64)
    e = expected.astype(np.float64)
    if not np.all(np.isfinite(a)):
        res["reason"] = "nonfinite_output"
        res["failing_count"] = int(np.count_nonzero(~np.isfinite(a)))
        return res
    err = np.abs(a - e)
    allowed = atol + rtol * np.abs(e)
    norm = err / allowed
    idx = int(np.argmax(norm)) if norm.size else 0
    res.update({
        "max_abs_error": float(err.max()) if err.size else 0.0,
        "max_norm_error": float(norm.max()) if norm.size else 0.0,
        "worst_index": list(np.unravel_index(idx, e.shape)) if norm.size else [0, 0],
        "expected_at_worst": float(e.flat[idx]) if norm.size else 0.0,
        "actual_at_worst": float(a.flat[idx]) if norm.size else 0.0,
        "failing_count": int(np.count_nonzero(norm > 1.0)),
    })
    res["worst_index"] = [int(v) for v in res["worst_index"]]
    res["pass"] = res["failing_count"] == 0
    if not res["pass"]:
        res["reason"] = "numeric_mismatch"
    return res


def write_frame(stream, header: dict, payload: bytes = b"") -> None:
    hb = canonical_json(header)
    if len(hb) > MAX_HEADER_BYTES:
        raise ContractError("header too large")
    stream.write(struct.pack(">I", len(hb)))
    stream.write(hb)
    if payload:
        stream.write(payload)
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stream closed")
        buf += chunk
    return buf


def read_frame(stream) -> tuple[dict, bytes]:
    (hlen,) = struct.unpack(">I", _read_exact(stream, 4))
    if hlen > MAX_HEADER_BYTES:
        raise ContractError("header too large")
    header = loads_strict(_read_exact(stream, hlen))
    if not isinstance(header, dict):
        raise ContractError("header must be an object")
    n = header.get("byte_count", 0)
    if type(n) is not int or n < 0 or n > MAX_TENSOR_BYTES:
        raise ContractError("bad byte_count")
    payload = _read_exact(stream, n) if n else b""
    return header, payload

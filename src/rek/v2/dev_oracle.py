"""Public rek.proto/2 development oracle with REK-authored dev targets (scalar float64 math, independent of the solver IR) and out-of-grammar negatives; run as `python -m rek.v2.dev_oracle`."""
from __future__ import annotations

import math
import random
import sys
import time

import numpy as np

from rek.v2.proto import BUDGET_ELEMENTS, BUDGET_QUERIES, BUDGET_SECONDS, PROTO2, ProtoError, pack_tensors, read_frame, unpack_tensors, write_frame


def _rms_in(h, eps):
    return 1.0 / math.sqrt(math.fsum(v * v for v in h) / len(h) + eps)


def _sig(v):
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    z = math.exp(v)
    return z / (1.0 + z)


def fused_add_rms_w(x, r, w, b):
    h = [a + c for a, c in zip(x, r)]
    s = _rms_in(h, 1e-5)
    return [v * s * wi for v, wi in zip(h, w)], h


def fused_add_rms_wb(x, r, w, b):
    h = [a + c for a, c in zip(x, r)]
    s = _rms_in(h, 3.7e-6)
    return [v * s * wi + bi for v, wi, bi in zip(h, w, b)], h


def fused_add_rms_gemma(x, r, w, b):
    h = [a + c for a, c in zip(x, r)]
    s = _rms_in(h, 1e-6)
    return [v * s * (1.0 + wi) for v, wi in zip(h, w)], h


def rms_outside_w(x, r, w, b):
    d = math.sqrt(math.fsum(v * v for v in x) / len(x)) + 2.5e-4
    return [v / d * wi for v, wi in zip(x, w)], None


def layernorm_wb(x, r, w, b):
    m = math.fsum(x) / len(x)
    c = [v - m for v in x]
    var = math.fsum(v * v for v in c) / len(x)
    s = 1.0 / math.sqrt(var + 1e-5)
    return [v * s * wi + bi for v, wi, bi in zip(c, w, b)], None


def softmax(x, r, w, b):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    t = math.fsum(e)
    return [v / t for v in e], None


def silu_w(x, r, w, b):
    return [v * _sig(v) * wi for v, wi in zip(x, w)], None


def tanh_affine(x, r, w, b):
    return [math.tanh(v * wi) + bi for v, wi, bi in zip(x, w, b)], None


def maxabs_norm(x, r, w, b):
    d = max(abs(v) for v in x) + 1e-3
    return [v / d for v in x], None


def gelu_residual(x, r, w, b):
    h = [a + c for a, c in zip(x, r)]
    return [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in h], h


def l2_inside(x, r, w, b):
    s = 1.0 / math.sqrt(math.fsum(v * v for v in x) + 1e-6)
    return [v * s for v in x], None


def gauss_scaled(x, r, w, b):
    return [math.exp(-0.37 * v * v) for v in x], None


def x_sigmoid_scaled(x, r, w, b):
    return [v * _sig(1.37 * v) for v in x], None


def tanh_scaled_wb(x, r, w, b):
    return [math.tanh(0.61 * v) * wi + bi for v, wi, bi in zip(x, w, b)], None


def gelu_tanh(x, r, w, b):
    c = math.sqrt(2.0 / math.pi)
    return [0.5 * v * (1.0 + math.tanh(c * (v + 0.044715 * v ** 3))) for v in x], None


def tanh_shift(x, r, w, b):
    return [math.tanh(v - 0.37) for v in x], None


def sigmoid_affine_w(x, r, w, b):
    return [_sig(1.3 * v + 0.2) * wi for v, wi in zip(x, w)], None


def gelu_sigmoid_cubic(x, r, w, b):
    return [v * _sig(1.6 * (v + 0.05 * v ** 3)) for v in x], None


def tanh_plus_half_x(x, r, w, b):
    return [math.tanh(v) + 0.5 * v for v in x], None


def silu_plus_r(x, r, w, b):
    return [v * _sig(v) + c for v, c in zip(x, r)], None


def shifted_sumabs_norm(x, r, w, b):
    s = [v + 1.5 for v in x]
    d = math.fsum(abs(v) for v in s)
    return [v / d for v in s], None


def rms_big_eps(x, r, w, b):
    s = _rms_in(x, 0.2)
    return [v * s for v in x], None


def rms_tiny_eps(x, r, w, b):
    s = _rms_in(x, 1e-12)
    return [v * s for v in x], None


def gelu_tanh_res_wb(x, r, w, b):
    h = [a + c for a, c in zip(x, r)]
    g, _ = gelu_tanh(h, r, w, b)
    return [v * wi + bi for v, wi, bi in zip(g, w, b)], h


def clamp30_neg(x, r, w, b):
    return [max(-30.0, min(30.0, v)) * wi for v, wi in zip(x, w)], None


def block1024_rms_neg(x, r, w, b):
    head = x[:1024]
    s = 1.0 / math.sqrt(math.fsum(v * v for v in head) / len(head) + 1e-6)
    return [v * s * wi for v, wi in zip(x, w)], None


def median_neg(x, r, w, b):
    s = sorted(x)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return [v - med for v in x], None


def position_neg(x, r, w, b):
    n = len(x)
    return [v * (j + 1) / n for j, v in enumerate(x)], None


def cumsum_neg(x, r, w, b):
    out, acc = [], 0.0
    for v in x:
        acc += v
        out.append(acc)
    return out, None


def reverse_neg(x, r, w, b):
    return [v * wi for v, wi in zip(reversed(x), w)], None


def softplus_neg(x, r, w, b):
    return [max(v, 0.0) + math.log1p(math.exp(-abs(v))) for v in x], None


ROWWISE = {
    "dev-fused-add-rms-w": (fused_add_rms_w, ["x", "r", "w"], True),
    "dev-fused-add-rms-wb": (fused_add_rms_wb, ["x", "r", "w", "b"], True),
    "dev-fused-add-rms-gemma": (fused_add_rms_gemma, ["x", "r", "w"], True),
    "dev-rms-outside-w": (rms_outside_w, ["x", "w"], False),
    "dev-layernorm-wb": (layernorm_wb, ["x", "w", "b"], False),
    "dev-softmax": (softmax, ["x"], False),
    "dev-silu-w": (silu_w, ["x", "w"], False),
    "dev-tanh-affine": (tanh_affine, ["x", "w", "b"], False),
    "dev-maxabs-norm": (maxabs_norm, ["x"], False),
    "dev-gelu-residual": (gelu_residual, ["x", "r"], True),
    "dev-l2-inside": (l2_inside, ["x"], False),
    "dev-gauss-scaled": (gauss_scaled, ["x"], False),
    "dev-x-sigmoid-scaled": (x_sigmoid_scaled, ["x"], False),
    "dev-tanh-scaled-wb": (tanh_scaled_wb, ["x", "w", "b"], False),
    "dev-gelu-tanh": (gelu_tanh, ["x"], False),
    "dev-tanh-shift": (tanh_shift, ["x"], False),
    "dev-sigmoid-affine-w": (sigmoid_affine_w, ["x", "w"], False),
    "dev-gelu-sigmoid-cubic": (gelu_sigmoid_cubic, ["x"], False),
    "dev-tanh-plus-half-x": (tanh_plus_half_x, ["x"], False),
    "dev-silu-plus-r": (silu_plus_r, ["x", "r"], False),
    "dev-shifted-sumabs-norm": (shifted_sumabs_norm, ["x"], False),
    "dev-rms-big-eps": (rms_big_eps, ["x"], False),
    "dev-rms-tiny-eps": (rms_tiny_eps, ["x"], False),
    "neg-cumsum": (cumsum_neg, ["x"], False),
    "neg-row-reverse": (reverse_neg, ["x", "w"], False),
    "neg-softplus": (softplus_neg, ["x"], False),
    "neg-median-center": (median_neg, ["x"], False),
    "neg-position": (position_neg, ["x"], False),
    "neg-clamp30-w": (clamp30_neg, ["x", "w"], False),
    "neg-block1024-rms-w": (block1024_rms_neg, ["x", "w"], False),
    "edge-gelu-tanh-res-wb": (gelu_tanh_res_wb, ["x", "r", "w", "b"], True),
}
SPECIAL = {
    "neg-cross-row": (["x"], False),
    "neg-nondeterministic": (["x", "w"], False),
}
DEV_POSITIVE = [k for k in ROWWISE if k.startswith("dev-")]
DEV_NEGATIVE = [k for k in ROWWISE if k.startswith("neg-")] + list(SPECIAL)
DEV_EDGE = [k for k in ROWWISE if k.startswith("edge-")]
TARGETS = DEV_POSITIVE + DEV_NEGATIVE + DEV_EDGE


def contract_of(tid: str) -> tuple[list[str], bool]:
    if tid in ROWWISE:
        return ROWWISE[tid][1], ROWWISE[tid][2]
    return SPECIAL[tid]


def reference(tid: str, inputs: dict[str, np.ndarray], rng: random.Random | None = None) -> dict[str, np.ndarray]:
    names, has_res = contract_of(tid)
    x = np.asarray(inputs["x"], dtype=np.float64)
    rows, width = x.shape
    r = np.asarray(inputs.get("r", np.zeros_like(x)), dtype=np.float64)
    w = [float(v) for v in inputs.get("w", np.ones(width))]
    b = [float(v) for v in inputs.get("b", np.zeros(width))]
    out = np.zeros((rows, width))
    res = np.zeros((rows, width))
    if tid == "neg-cross-row":
        colmean = [math.fsum(float(x[i, j]) for i in range(rows)) / rows for j in range(width)]
        out = np.array([[float(x[i, j]) - colmean[j] for j in range(width)] for i in range(rows)])
    elif tid == "neg-nondeterministic":
        g = rng or random.Random()
        out = np.array([[math.tanh(float(x[i, j])) * w[j] + g.uniform(-1e-3, 1e-3) for j in range(width)] for i in range(rows)])
    else:
        fn = ROWWISE[tid][0]
        for i in range(rows):
            o, h = fn([float(v) for v in x[i]], [float(v) for v in r[i]], w, b)
            out[i] = o
            if h is not None:
                res[i] = h
    result = {"out": out.astype(np.float32)}
    if has_res:
        result["residual"] = res.astype(np.float32)
    return result


class DevOracle:
    def __init__(self) -> None:
        self.used: dict[str, list] = {}
        self.replay: dict[str, tuple[bytes, dict, bytes]] = {}
        self.rng = random.Random(time.time_ns())

    def _err(self, rid, code: str) -> tuple[dict, bytes]:
        return {"rev": PROTO2, "status": "error", "request_id": rid, "error": code, "byte_count": 0}, b""

    def handle(self, h: dict, payload: bytes) -> tuple[dict, bytes]:
        rid = h.get("request_id") if isinstance(h.get("request_id"), str) else ""
        if h.get("rev") != PROTO2:
            return self._err(rid, "rejected")
        op = h.get("op")
        if op == "list" and set(h) == {"rev", "op", "request_id", "byte_count"}:
            return {"rev": PROTO2, "status": "ok", "request_id": rid, "targets": list(TARGETS), "byte_count": 0}, b""
        if op == "close":
            return {"rev": PROTO2, "status": "ok", "request_id": rid, "byte_count": 0}, b""
        tid = h.get("target_id")
        if tid not in TARGETS:
            return self._err(rid, "rejected")
        names, has_res = contract_of(tid)
        if op == "describe" and set(h) == {"rev", "op", "request_id", "target_id", "byte_count"}:
            contract = {"inputs": names, "outputs": ["out", "residual"] if has_res else ["out"], "dtype": "float32", "budget": {"queries": BUDGET_QUERIES, "elements": BUDGET_ELEMENTS, "seconds": BUDGET_SECONDS}}
            return {"rev": PROTO2, "status": "ok", "request_id": rid, "contract": contract, "byte_count": 0}, b""
        if op != "query" or set(h) != {"rev", "op", "request_id", "target_id", "inputs", "byte_count"}:
            return self._err(rid, "rejected")
        key = f"{tid}\x00{rid}"
        if key in self.replay:
            old_payload, old_h, old_body = self.replay[key]
            if old_payload != payload:
                return self._err(rid, "integrity")
            return old_h, old_body
        state = self.used.setdefault(tid, [0, 0, None])
        if state[2] is None:
            state[2] = time.monotonic()
        try:
            tensors = unpack_tensors(h["inputs"], payload, tuple(names))
        except ProtoError as exc:
            state[0] += 1
            return self._err(rid, "integrity" if str(exc) == "integrity" else "rejected")
        n_el = sum(int(v.size) for v in tensors.values())
        if state[0] >= BUDGET_QUERIES or state[1] + n_el > BUDGET_ELEMENTS or time.monotonic() - state[2] > BUDGET_SECONDS:
            return self._err(rid, "budget_exhausted")
        state[0] += 1
        state[1] += n_el
        if not self._valid(tensors, names):
            return self._err(rid, "rejected")
        res = reference(tid, tensors, self.rng)
        if not all(np.all(np.isfinite(v)) for v in res.values()):
            return self._err(rid, "rejected")
        order = ["out", "residual"] if has_res else ["out"]
        entries, body = pack_tensors([(n, res[n]) for n in order])
        resp = {"rev": PROTO2, "status": "ok", "request_id": rid, "outputs": entries, "byte_count": len(body)}
        self.replay[key] = (payload, resp, body)
        return resp, body

    @staticmethod
    def _valid(t: dict[str, np.ndarray], names: list[str]) -> bool:
        if set(t) != set(names):
            return False
        x = t["x"]
        if x.ndim != 2 or not (1 <= x.shape[0] <= 64 and 1 <= x.shape[1] <= 4096):
            return False
        for n, v in t.items():
            want = x.shape if n in ("x", "r") else (x.shape[1],)
            if v.shape != want or not np.all(np.isfinite(v)) or np.max(np.abs(v)) > 4096.0:
                return False
        return True


def serve(stdin=None, stdout=None) -> int:
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    oracle = DevOracle()
    while True:
        try:
            h, payload = read_frame(stdin)
        except EOFError:
            return 0
        except (ProtoError, ValueError):
            write_frame(stdout, {"rev": PROTO2, "status": "error", "request_id": "", "error": "rejected", "byte_count": 0})
            continue
        resp, body = oracle.handle(h, payload)
        write_frame(stdout, resp, body)
        if h.get("op") == "close":
            return 0


if __name__ == "__main__":
    raise SystemExit(serve())

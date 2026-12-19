"""Client for the rek.proto/2 attention wire (AMENDMENT-2) that runs the T8 identifier per target and writes rek.pred/2 files with a shape-generic NumPy CPU module."""

from __future__ import annotations

import hashlib
import json
import math
import os
import select
import shlex
import struct
import subprocess
from pathlib import Path

import numpy as np

from .identify import identify
from .spec import AttnSpec

REV = "rek.proto/2"
INPUT_NAMES = ("q", "k", "v")
HEADS_Q = 6
HEADS_KV = 3
HEAD_DIM = 16
SCALE_CHECK_DIM = 9
SCALE_CHECK_DV = 6
SCALE_CHECK_TOL = 1e-4
QUERY_BUDGET = 24
RESERVED_QUERIES = 6
CROSS_ELEMENTS = 6000
CROSS_HEADS = ((8, 2), (9, 3), (12, 4), (12, 3), (15, 5))
READ_TIMEOUT = 20.0
MAX_REPLY_BYTES = 1 << 26
DESYNC_CODES = ("timeout", "oversize", "bad_reply", "request_id_mismatch", "worker_closed", "rev_mismatch")


class WireError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


class WireClient:
    def __init__(self, worker_cmd: str, cwd: str | None = None, read_timeout: float = READ_TIMEOUT):
        self.proc = subprocess.Popen(shlex.split(worker_cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     cwd=cwd, bufsize=0)
        self.counter = 0
        self.read_timeout = read_timeout
        self.broken = False

    def _fail(self, code: str):
        if code in DESYNC_CODES:
            self.broken = True
        raise WireError(code)

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        fd = self.proc.stdout.fileno()
        while len(buf) < n:
            ready, _, _ = select.select([fd], [], [], self.read_timeout)
            if not ready:
                self._fail("timeout")
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                self._fail("worker_closed")
            buf += chunk
        return buf

    def _exchange(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        if self.broken:
            raise WireError("worker_closed")
        raw = canonical(header)
        try:
            self.proc.stdin.write(struct.pack(">I", len(raw)) + raw + payload)
            self.proc.stdin.flush()
        except OSError:
            self._fail("worker_closed")
        size = struct.unpack(">I", self._read_exact(4))[0]
        if size > MAX_REPLY_BYTES:
            self._fail("oversize")
        try:
            reply = json.loads(self._read_exact(size))
        except (ValueError, UnicodeDecodeError):
            self._fail("bad_reply")
        if not isinstance(reply, dict):
            self._fail("bad_reply")
        count = reply.get("byte_count", 0)
        if not isinstance(count, int) or count < 0 or count > MAX_REPLY_BYTES:
            self._fail("oversize")
        body = self._read_exact(count)
        if reply.get("request_id") != header.get("request_id"):
            self._fail("request_id_mismatch")
        if reply.get("rev", REV) != REV:
            self._fail("rev_mismatch")
        if reply.get("status") != "ok":
            raise WireError(str(reply.get("error", "unknown")))
        return reply, body

    def _next_id(self, op: str) -> str:
        self.counter += 1
        return f"t8c-{op}-{self.counter}"

    def list_targets(self) -> list[str]:
        reply, _ = self._exchange({"rev": REV, "op": "list", "request_id": self._next_id("list"), "byte_count": 0})
        return list(reply["targets"])

    def describe(self, target_id: str) -> dict:
        reply, _ = self._exchange({"rev": REV, "op": "describe", "request_id": self._next_id("describe"),
                                   "target_id": target_id, "byte_count": 0})
        return reply["contract"]

    def query(self, target_id: str, q, k, v) -> np.ndarray:
        arrays = {"q": q, "k": k, "v": v}
        inputs, payload = [], b""
        for name in INPUT_NAMES:
            data = np.ascontiguousarray(arrays[name], dtype="<f4")
            blob = data.tobytes()
            inputs.append({"name": name, "dtype": "float32", "shape": list(data.shape), "byte_count": len(blob),
                           "sha256": hashlib.sha256(blob).hexdigest()})
            payload += blob
        header = {"rev": REV, "op": "query", "request_id": self._next_id("query"), "target_id": target_id,
                  "inputs": inputs, "byte_count": len(payload)}
        reply, body = self._exchange(header, payload)
        outs = reply.get("outputs")
        if not isinstance(outs, list) or len(outs) != 1 or not isinstance(outs[0], dict) or outs[0].get("name") != "out":
            raise WireError("bad_outputs")
        meta = outs[0]
        want = [int(np.asarray(q).shape[0]), int(np.asarray(q).shape[1]), int(np.asarray(v).shape[2])]
        if meta.get("dtype", "float32") != "float32":
            raise WireError("bad_dtype")
        if list(meta.get("shape", [])) != want or len(body) != 4 * int(np.prod(want)):
            raise WireError("shape_mismatch")
        if int(meta.get("byte_count", len(body))) != len(body):
            raise WireError("shape_mismatch")
        if meta.get("sha256") != hashlib.sha256(body).hexdigest():
            raise WireError("integrity")
        return np.frombuffer(body, dtype="<f4").reshape(want).astype(np.float32)

    def close(self):
        if self.broken:
            self.proc.kill()
            self.proc.wait()
            return
        try:
            self._exchange({"rev": REV, "op": "close", "request_id": self._next_id("close"), "byte_count": 0})
        except (WireError, OSError, struct.error):
            pass
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


MODULE_TEMPLATE = '''"""Shape-generic float64 attention module emitted by REK T8c: {label}."""

import numpy as np

SCALE = {scale!r}
SCALE_RULE = {scale_rule!r}
SOFTCAP = {softcap!r}
CAUSAL = {causal!r}
WINDOW = {window!r}
EMPTY_ROWS = {empty_rows!r}
GROUPING = {grouping!r}


def kv_index(heads_q, heads_kv):
    group = heads_q // heads_kv
    heads = np.arange(heads_q)
    return heads // group if GROUPING == "blocked" else heads % heads_kv


def visible(lq, lk):
    rows = np.arange(lq)[:, None]
    cols = np.arange(lk)[None, :]
    if CAUSAL == "none":
        return np.ones((lq, lk), dtype=bool)
    last = rows + (lk - lq if CAUSAL == "bottom_right" else 0)
    keep = cols <= last
    if WINDOW is not None:
        keep &= cols > last - WINDOW
    return keep


def run(q, k, v):
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    heads_q, lq, d = q.shape
    heads_kv, lk, _ = k.shape
    index = kv_index(heads_q, heads_kv)
    scale = 1.0 / np.sqrt(d) if SCALE_RULE == "rsqrt_d" else SCALE
    scores = np.matmul(q, np.swapaxes(k[index], 1, 2)) * scale
    if SOFTCAP is not None:
        scores = SOFTCAP * np.tanh(scores / SOFTCAP)
    keep = visible(lq, lk)
    empty = ~keep.any(axis=1)
    masked = np.where(keep[None], scores, -np.inf)
    top = np.where(empty[None, :, None], 0.0, masked.max(axis=2, keepdims=True, initial=-np.inf))
    weights = np.where(keep[None], np.exp(masked - top), 0.0)
    denom = np.where(empty[None, :, None], 1.0, weights.sum(axis=2, keepdims=True))
    out = np.matmul(weights / denom, v[index])
    if empty.any():
        out[:, empty, :] = np.nan if EMPTY_ROWS == "nan" else (0.0 if EMPTY_ROWS == "zero" else v[index].mean(axis=1)[:, None, :])
    return {{"out": out.astype(np.float32)}}
'''


def module_source(spec, grouping: str, scale_rule: str) -> str:
    return MODULE_TEMPLATE.format(
        label=f"{grouping}, causal={spec.causal}, window={spec.window}, softcap={spec.softcap}",
        scale=float(spec.scale), scale_rule=scale_rule,
        softcap=None if spec.softcap is None else float(spec.softcap),
        causal=spec.causal, window=spec.window, empty_rows=spec.empty_rows, grouping=grouping)


def load_module(source: str):
    import types

    module = types.ModuleType("t8c_cpu")
    exec(compile(source, "<t8c_cpu>", "exec"), module.__dict__)
    return module


def grouping_of(head_map_label: str) -> str | None:
    if head_map_label in ("gqa_grouped", "mha", "mqa"):
        return "blocked"
    if head_map_label == "gqa_tiled":
        return "interleaved"
    return None


def long_sizes_for(contract: dict, heads_q: int, d: int, dv: int):
    max_len = int(contract["length"][1])
    max_work = int(contract["max_work"])
    per_row = heads_q * (d + dv)
    longest = min(max_len, max_work // (per_row * 2))
    return ([longest, longest // 2], [longest, longest // 2])


def scale_rule_check(send, spec, grouping: str) -> str | None:
    rng = np.random.default_rng(31)
    q = rng.standard_normal((HEADS_Q, 5, SCALE_CHECK_DIM)).astype(np.float32)
    k = rng.standard_normal((HEADS_KV, 9, SCALE_CHECK_DIM)).astype(np.float32)
    v = rng.standard_normal((HEADS_KV, 9, SCALE_CHECK_DV)).astype(np.float32)
    out = send(q, k, v).astype(np.float64)
    for rule in ("rsqrt_d", "constant"):
        module = load_module(module_source(spec, grouping, rule))
        pred = module.run(q, k, v)["out"].astype(np.float64)
        if np.array_equal(np.isnan(pred), np.isnan(out)):
            err = np.abs(np.nan_to_num(pred - out)) / (1.0 + np.abs(np.nan_to_num(pred)))
            if np.max(err) <= SCALE_CHECK_TOL:
                return rule
    return None


def head_map_configs(contract):
    top = int(contract.get("heads", [1, 16])[1])
    top -= top % 2
    if top < 4:
        return []
    return [(top, 2), (top, top // 2)]


def head_map_check(send, grouping, contract):
    module = load_module(module_source(AttnSpec(2, 1, 1, 1.0), grouping, "constant"))
    for hq, hkv in head_map_configs(contract):
        q = np.zeros((hq, 1, 1), np.float32)
        k = np.zeros((hkv, 1, 1), np.float32)
        v = np.eye(hkv, dtype=np.float32)[:, None, :]
        out = send(q, k, v).astype(np.float64)
        seen = out[:, 0, :]
        want = np.eye(hkv)[module.kv_index(hq, hkv)]
        if not np.allclose(seen, want, atol=1e-6):
            got = [int(np.argmax(r)) if np.isclose(r.max(), 1.0, atol=1e-6) else -1 for r in seen]
            return f"heads {hq}/{hkv}: kv head per q head {got}, module expects {list(module.kv_index(hq, hkv))}"
    return None


def cross_shape_check(send, spec, grouping, rule, seed, contract, calls=2):
    rng = np.random.default_rng([int(seed), 11])
    module = load_module(module_source(spec, grouping, rule))
    max_len = int(contract.get("length", [1, 64])[1])
    max_work = int(contract.get("max_work", 1 << 20))
    for call in range(calls):
        hq, hkv = CROSS_HEADS[int(rng.integers(len(CROSS_HEADS)))]
        d = int(rng.integers(2, SCALE_CHECK_DIM)) if call % 2 == 0 else int(rng.integers(HEAD_DIM + 1, 41))
        dv = int(rng.integers(1, 33))
        lq, lk = int(rng.integers(1, max_len + 1)), int(rng.integers(1, max_len + 1))
        while ((hq * lq * lk * (d + dv) > max_work or hq * lq * d + hkv * lk * (d + dv) > CROSS_ELEMENTS)
               and (lq > 1 or lk > 1)):
            lq, lk = max(1, lq * 3 // 4), max(1, lk * 3 // 4)
        gain = float(rng.choice([1.0, 3.0]))
        q = (rng.standard_normal((hq, lq, d)) * gain).astype(np.float32)
        k = (rng.standard_normal((hkv, lk, d)) * gain).astype(np.float32)
        v = rng.standard_normal((hkv, lk, dv)).astype(np.float32)
        out = send(q, k, v).astype(np.float64)
        pred = module.run(q, k, v)["out"].astype(np.float64)
        if not np.array_equal(np.isnan(pred), np.isnan(out)):
            return f"NaN pattern at heads {hq}/{hkv} d={d} dv={dv} lq={lq} lk={lk}"
        err = np.abs(np.nan_to_num(pred - out)) / (1.0 + np.abs(np.nan_to_num(pred)))
        if np.max(err) > SCALE_CHECK_TOL:
            return f"rel err {float(np.max(err)):.3g} at heads {hq}/{hkv} d={d} dv={dv} lq={lq} lk={lk}"
    return None


WIRE_STATUS = {"timeout": "timeout", "worker_closed": "timeout", "oversize": "invalid_response",
               "bad_reply": "invalid_response", "request_id_mismatch": "invalid_response",
               "rev_mismatch": "invalid_response", "bad_outputs": "invalid_response", "bad_dtype": "invalid_response",
               "shape_mismatch": "invalid_response", "integrity": "invalid_response"}


def abstained(target_id: str, queries: int, reason: str, category: str = "abstained") -> dict:
    return {"record": {"target_id": target_id, "status": "abstained", "expression": None, "cpu_module": None,
                       "queries_used": queries}, "source": None, "evidence": {"category": category},
            "reason": reason if category == "abstained" else f"{category}: {reason}"}


def solve_target(client: WireClient, target_id: str, seed: int | None = None) -> dict:
    try:
        contract = client.describe(target_id)
    except WireError as exc:
        return abstained(target_id, 0, f"describe failed: {exc.code}", WIRE_STATUS.get(exc.code, "abstained"))
    if list(contract.get("inputs", [])) != list(INPUT_NAMES):
        return abstained(target_id, 0, "contract inputs are not q, k, v")
    used = {"n": 0, "wire": None}

    def send(q, k, v):
        used["n"] += 1
        try:
            return client.query(target_id, q, k, v)
        except WireError as exc:
            used["wire"] = exc.code
            raise

    def wire_failure(reason):
        code = used["wire"]
        return abstained(target_id, used["n"], f"{reason}: {code}", WIRE_STATUS.get(code, "abstained"))

    long_sizes = long_sizes_for(contract, HEADS_Q, HEAD_DIM, HEAD_DIM)
    budget_info = contract.get("budget", {})
    budget = int(budget_info.get("queries", QUERY_BUDGET)) - RESERVED_QUERIES
    elements = budget_info.get("elements")
    reserve = HEADS_Q * 5 * SCALE_CHECK_DIM + HEADS_KV * 9 * (SCALE_CHECK_DIM + SCALE_CHECK_DV) + 2 * CROSS_ELEMENTS
    max_elements = None if elements is None else int(elements) - reserve
    max_len = int(contract["length"][1]) if "length" in contract else None
    result = identify(send, HEADS_Q, HEADS_KV, HEAD_DIM, budget=budget, long_sizes=long_sizes, max_len=max_len,
                      max_elements=max_elements, seed=seed, max_work=int(contract["max_work"]) if "max_work" in contract else None)
    if used["wire"] in WIRE_STATUS:
        return wire_failure("wire fault during identification")
    if result.status == "abstain" or result.spec is None:
        return abstained(target_id, used["n"], result.reason)
    grouping = grouping_of(result.classes["head_map"][0])
    if grouping is None:
        return abstained(target_id, used["n"], "head map is neither blocked nor interleaved")
    try:
        rule = scale_rule_check(send, result.spec, grouping) if result.classes.get("scale") != ["unobservable"] else "rsqrt_d"
    except WireError as exc:
        if exc.code in WIRE_STATUS:
            return wire_failure("wire fault during the scale check")
        return abstained(target_id, used["n"], f"scale check failed: {exc.code}")
    if rule is None:
        return abstained(target_id, used["n"], "scale rule check failed at a second head dimension")
    try:
        cross = cross_shape_check(send, result.spec, grouping, rule, result.classes.get("verify", {}).get("seed", 0),
                                  contract)
    except WireError as exc:
        if exc.code in WIRE_STATUS:
            return wire_failure("wire fault during the cross-shape check")
        return abstained(target_id, used["n"], f"cross-shape check failed: {exc.code}")
    if cross is not None:
        return abstained(target_id, used["n"], f"module differs at another head count or head dimension: {cross}")
    try:
        mapping = head_map_check(send, grouping, contract)
    except WireError as exc:
        if exc.code in WIRE_STATUS:
            return wire_failure("wire fault during the head-map check")
        return abstained(target_id, used["n"], f"head-map check failed: {exc.code}")
    if mapping is not None:
        return abstained(target_id, used["n"], f"head grouping differs at a larger group size: {mapping}")
    spec = result.spec
    window_class = result.classes.get("window", [None])
    envelope = dict(result.classes.get("envelope", {}))
    envelope["head_map_checked"] = [list(c) for c in head_map_configs(contract)]
    envelope["cross_shape_checked"] = True
    envelope["note"] = ("each property is claimed only inside its own envelope: mask and window up to mask_window, "
                        "scale up to scale.max_lk (plus two cross-shape calls), clamps and reduced precision up to "
                        "precision_clamp.max_abs_logit; the sampled verify maximum carries no guarantee")
    evidence = {"verify": result.classes.get("verify"), "window_class": [str(w) for w in window_class],
                "identifier_status": result.status, "envelope": envelope}
    expression = (f"attn grouping={grouping} scale={'rsqrt_d' if rule == 'rsqrt_d' else repr(float(spec.scale))} "
                  f"softcap={spec.softcap} causal={spec.causal} window={spec.window} empty_rows={spec.empty_rows} "
                  f"identifier_status={result.status}")
    if len(window_class) > 1:
        evidence["equivalence_class"] = [expression.replace("window=None", f"window={w}") for w in window_class]
        evidence["category"] = "ambiguous"
        record = {"target_id": target_id, "status": "abstained", "expression": None, "cpu_module": None,
                  "queries_used": used["n"]}
        return {"record": record, "source": None, "evidence": evidence,
                "reason": f"ambiguous: window not resolved within the contract length: {window_class}"}
    record = {"target_id": target_id, "status": "identified", "expression": expression,
              "cpu_module": f"{target_id}_cpu.py", "queries_used": used["n"]}
    return {"record": record, "source": module_source(spec, grouping, rule), "evidence": evidence, "reason": ""}


def solve_all(worker_cmd: str, out_dir: Path, cwd: str | None = None, only: list[str] | None = None,
              read_timeout: float = READ_TIMEOUT) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = WireClient(worker_cmd, cwd, read_timeout)
    summary = []
    try:
        targets = client.list_targets()
        for target_id in targets:
            if only and target_id not in only:
                continue
            if client.broken:
                client.close()
                client = WireClient(worker_cmd, cwd, read_timeout)
            try:
                solved = solve_target(client, target_id)
            except Exception as exc:
                solved = abstained(target_id, 0, f"internal error: {type(exc).__name__}", "internal_error")
            record = solved["record"]
            if solved["source"] is not None:
                (out_dir / record["cpu_module"]).write_text(solved["source"])
            (out_dir / f"{target_id}.json").write_text(json.dumps(record, sort_keys=True, indent=1))
            if solved.get("evidence") is not None:
                (out_dir / f"{target_id}.evidence.json").write_text(json.dumps(solved["evidence"], sort_keys=True,
                                                                               indent=1, default=str))
            summary.append({**record, "reason": solved["reason"]})
    finally:
        client.close()
    return summary

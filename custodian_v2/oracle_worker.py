"""rek.proto/2 oracle worker: serves one sealed batch over framed stdio with durable per-target budgets, exact replay and uniform error replies."""
from __future__ import annotations

import os
import re
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import attention  # noqa: E402
import semantics  # noqa: E402
import store  # noqa: E402
from wire import (  # noqa: E402
    ABS_BOUND, MAX_PAYLOAD_BYTES, MAX_REQUEST_ID, MAX_ROWS, MAX_WIDTH, REV, WireError,
    canonical_json, f32_from_bytes, f32_to_bytes, framed_digest, read_exact, read_header,
    loads_strict, sha256_hex, write_frame,
)

QUERY_CAP = 24
ELEMENT_CAP = 131072
SECONDS_CAP = 60.0
FLOOR_BASE_S = 0.02
FLOOR_PER_CELL_S = 4e-6
FLOOR_PER_ATTN_UNIT_S = 2e-6
SPIN_S = 0.025
RID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,%d}$" % MAX_REQUEST_ID)
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
CANON_ORDER = ("x", "r", "w", "b", "q", "k", "v")
KEYS = {
    "list": {"rev", "op", "request_id", "byte_count"},
    "close": {"rev", "op", "request_id", "byte_count"},
    "describe": {"rev", "op", "request_id", "target_id", "byte_count"},
    "query": {"rev", "op", "request_id", "target_id", "inputs", "byte_count"},
}
INPUT_KEYS = {"name", "dtype", "shape", "byte_count", "sha256"}


class Reply(Exception):
    def __init__(self, code: str):
        self.code = code


def budget():
    return {"queries": QUERY_CAP, "elements": ELEMENT_CAP, "seconds": SECONDS_CAP}


def is_attn(target):
    return list(target["contract"]["inputs"]) == list(attention.NAMES)


def contract_of(target):
    c = target["contract"]
    if is_attn(target):
        return {
            "inputs": list(attention.NAMES),
            "outputs": ["out"],
            "dtype": "float32",
            "heads": [1, attention.MAX_HEADS],
            "length": [1, attention.MAX_LEN],
            "dim": [1, attention.MAX_DIM],
            "max_work": attention.MAX_WORK,
            "abs_bound": ABS_BOUND,
            "budget": budget(),
        }
    return {
        "inputs": [n for n in CANON_ORDER if n in c["inputs"]],
        "outputs": list(c["outputs"]),
        "dtype": "float32",
        "rows": [1, MAX_ROWS],
        "width": [1, MAX_WIDTH],
        "abs_bound": ABS_BOUND,
        "budget": budget(),
    }


def error_header(rid, code):
    return {"rev": REV, "status": "error", "request_id": rid, "error": code, "byte_count": 0}


def check_header(target, specs, payload_len):
    if not isinstance(specs, list) or not specs:
        raise Reply("rejected")
    want = set(target["contract"]["inputs"])
    shapes = {}
    total = 0
    for s in specs:
        if not isinstance(s, dict) or set(s) != INPUT_KEYS:
            raise Reply("rejected")
        name = s["name"]
        if name not in want or name in shapes or s["dtype"] != "float32":
            raise Reply("rejected")
        shape = s["shape"]
        if not isinstance(shape, list) or any(type(v) is not int for v in shape):
            raise Reply("rejected")
        n = 1
        for v in shape:
            n *= v
        if type(s["byte_count"]) is not int or s["byte_count"] != 4 * n or not isinstance(s["sha256"], str) or not SHA_RE.match(s["sha256"]):
            raise Reply("rejected")
        shapes[name] = shape
        total += s["byte_count"]
    if set(shapes) != want or total != payload_len:
        raise Reply("rejected")
    if is_attn(target):
        info = attention.check_shapes(shapes)
        if info is None:
            raise Reply("rejected")
        info["shapes"] = shapes
        info["floor"] = FLOOR_BASE_S + FLOOR_PER_ATTN_UNIT_S * info["work"]
        return info
    xs = shapes["x"]
    if len(xs) != 2 or not (1 <= xs[0] <= MAX_ROWS and 1 <= xs[1] <= MAX_WIDTH):
        raise Reply("rejected")
    rows, width = xs
    for name, shape in shapes.items():
        if shape != ([rows, width] if name in ("x", "r") else [width]):
            raise Reply("rejected")
    n_el = sum(rows * width if k in ("x", "r") else width for k in shapes)
    return {"rows": rows, "width": width, "n_el": n_el, "out_shape": [rows, width], "shapes": shapes,
            "floor": response_floor(rows, width)}


def _nest(flat, shape):
    if len(shape) == 1:
        return list(flat)
    step = len(flat) // shape[0]
    return [_nest(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def _flatten(v):
    if isinstance(v, list) and v and isinstance(v[0], list):
        return [t for sub in v for t in _flatten(sub)]
    return list(v)


def decode_inputs(specs, payload, geom):
    values = {}
    pos = 0
    for s in specs:
        chunk = payload[pos:pos + s["byte_count"]]
        pos += s["byte_count"]
        if sha256_hex(chunk) != s["sha256"]:
            raise Reply("integrity")
        flat = f32_from_bytes(chunk)
        for v in flat:
            if v != v or v > ABS_BOUND or v < -ABS_BOUND:
                raise Reply("rejected")
        values[s["name"]] = _nest(flat, s["shape"])
    return values


def wait_until(deadline):
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return
        if left > SPIN_S:
            time.sleep(left - SPIN_S)


def response_floor(rows, width):
    return FLOOR_BASE_S + FLOOR_PER_CELL_S * rows * width


def compute(target, values, ctx, ext):
    if target.get("kind") == "attn":
        return {"out": attention.attend(values["q"], values["k"], values["v"], target["params"])}
    if target.get("kind") == "attn_matrix":
        return ext.ATTN_FNS[target["fn"]](values, target.get("params", {}), ctx)
    if target.get("kind") == "matrix":
        return ext.MATRIX_FNS[target["fn"]](values, target.get("params", {}), ctx)
    return semantics.evaluate(target["spec"], values, getattr(ext, "ROW_OPS", None), ctx)


class Worker:
    def __init__(self, batch: str):
        self.batch = store.check_batch(batch)
        self.secret = store.load_secret(batch)
        self.ext = store.load_ext(None, batch)
        self.targets = {t["id"]: t for t in self.secret["targets"]}
        self.ids = sorted(self.targets)
        self.state_dir = os.path.join(store.secrets_root(), "state", batch)

    def _state_path(self, tid):
        return os.path.join(self.state_dir, f"{tid}.json")

    def _load_state(self, tid):
        p = self._state_path(tid)
        st = store.read_json(p) if os.path.exists(p) else {"queries": 0, "elements": 0, "first_query": None, "requests": {}}
        if not isinstance(st.get("pending"), dict) or "rid" in st["pending"]:
            old = st.get("pending")
            st["pending"] = {old["rid"]: {"digest": old["digest"], "elements": None}} if old else {}
        return st

    def _resp_path(self, tid, rid):
        return os.path.join(self.state_dir, "responses", tid, sha256_hex(rid.encode()) + ".bin")

    def _fail(self, tid, st, rid, digest, code):
        st["pending"].pop(rid, None)
        st["requests"][rid] = {"digest": digest, "error": code}
        store.atomic_write_json(self._state_path(tid), st)
        raise Reply(code)

    def handle_query(self, header, payload):
        started = time.monotonic()
        rid = header["request_id"]
        tid = header["target_id"]
        if not isinstance(tid, str) or tid not in self.targets:
            raise Reply("rejected")
        target = self.targets[tid]
        digest = framed_digest("rek.v2.query", [canonical_json({k: v for k, v in header.items() if k != "request_id"}), payload])
        with store.locked(os.path.join(self.state_dir, ".lock")):
            st = self._load_state(tid)
            rec = st["requests"].get(rid)
            if rec is not None:
                if rec["digest"] != digest:
                    raise Reply("integrity")
                if rec.get("error"):
                    raise Reply(rec["error"])
                with open(self._resp_path(tid, rid), "rb") as f:
                    return ("raw", f.read())
            pend = st["pending"].get(rid)
            if pend is not None and pend["digest"] != digest:
                raise Reply("integrity")
            if pend is None:
                now = time.time()
                if st["queries"] >= QUERY_CAP:
                    raise Reply("budget_exhausted")
                if st["first_query"] is not None and now - st["first_query"] > SECONDS_CAP:
                    raise Reply("budget_exhausted")
                if st["first_query"] is None:
                    st["first_query"] = now
                st["queries"] += 1
                try:
                    geom = check_header(target, header["inputs"], len(payload))
                except Reply as e:
                    self._fail(tid, st, rid, digest, e.code)
                n_el = geom["n_el"]
                if st["elements"] + n_el > ELEMENT_CAP:
                    self._fail(tid, st, rid, digest, "budget_exhausted")
                st["elements"] += n_el
                st["pending"][rid] = {"digest": digest, "elements": n_el}
                store.atomic_write_json(self._state_path(tid), st)
            else:
                geom = check_header(target, header["inputs"], len(payload))
                n_el = geom["n_el"]
                if pend["elements"] is not None and pend["elements"] != n_el:
                    raise Reply("integrity")
            try:
                values = decode_inputs(header["inputs"], payload, geom)
            except Reply as e:
                self._fail(tid, st, rid, digest, e.code)
            ctx = {"calls": st["queries"], "entropy": os.urandom(16)}
            try:
                outs = compute(target, values, ctx, self.ext)
            except Exception:
                self._fail(tid, st, rid, digest, "rejected")
            descs = []
            chunks = []
            for name in target["contract"]["outputs"]:
                data = f32_to_bytes(_flatten(outs[name]))
                chunks.append(data)
                descs.append({"name": name, "dtype": "float32", "shape": geom["out_shape"], "byte_count": len(data), "sha256": sha256_hex(data)})
            body = b"".join(chunks)
            resp = {"rev": REV, "status": "ok", "request_id": rid, "outputs": descs, "byte_count": len(body)}
            hb = canonical_json(resp)
            raw = struct.pack(">I", len(hb)) + hb + body
            store.atomic_write_bytes(self._resp_path(tid, rid), raw)
            st["requests"][rid] = {"digest": digest}
            st["pending"].pop(rid, None)
            store.atomic_write_json(self._state_path(tid), st)
        wait_until(started + geom["floor"])
        return ("raw", raw)

    def handle(self, header, payload):
        op = header.get("op")
        if op not in KEYS or set(header) != KEYS[op] or header.get("rev") != REV:
            raise Reply("rejected")
        if type(header["byte_count"]) is not int:
            raise Reply("rejected")
        if op != "query" and (header["byte_count"] != 0 or payload):
            raise Reply("rejected")
        rid = header["request_id"]
        if op == "list":
            return {"rev": REV, "status": "ok", "request_id": rid, "targets": self.ids, "byte_count": 0}
        if op == "close":
            return {"rev": REV, "status": "ok", "request_id": rid, "byte_count": 0}
        if op == "describe":
            tid = header["target_id"]
            if not isinstance(tid, str) or tid not in self.targets:
                raise Reply("rejected")
            return {"rev": REV, "status": "ok", "request_id": rid, "contract": contract_of(self.targets[tid]), "byte_count": 0}
        return self.handle_query(header, payload)


def serve(batch: str, inp, out) -> int:
    worker = Worker(batch)
    while True:
        try:
            hb = read_header(inp)
        except EOFError:
            return 0
        except (WireError, ValueError):
            write_frame(out, error_header("", "rejected"))
            return 2
        try:
            header = loads_strict(hb)
            if not isinstance(header, dict):
                raise WireError("not object")
        except (WireError, ValueError, UnicodeDecodeError):
            write_frame(out, error_header("", "rejected"))
            return 2
        n = header.get("byte_count", 0)
        if type(n) is not int or n < 0 or n > MAX_PAYLOAD_BYTES:
            write_frame(out, error_header("", "rejected"))
            return 2
        try:
            payload = read_exact(inp, n) if n else b""
        except EOFError:
            return 2
        rid = header.get("request_id")
        if not isinstance(rid, str) or not RID_RE.match(rid):
            write_frame(out, error_header("", "rejected"))
            continue
        try:
            res = worker.handle(header, payload)
        except Reply as e:
            write_frame(out, error_header(rid, e.code))
            continue
        except Exception:
            write_frame(out, error_header(rid, "rejected"))
            continue
        if isinstance(res, tuple):
            out.write(res[1])
            out.flush()
        else:
            write_frame(out, res)
            if header.get("op") == "close":
                return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "--batch":
        sys.stderr.write("usage: oracle_worker.py --batch A|B|dev\n")
        return 2
    try:
        store.check_batch(argv[1])
    except ValueError:
        sys.stderr.write("bad batch\n")
        return 2
    return serve(argv[1], sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    sys.exit(main())

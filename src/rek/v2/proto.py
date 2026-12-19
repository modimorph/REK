"""rek.proto/2 framing and oracle client: multi-input float32 queries with per-tensor digests and strict response validation."""
from __future__ import annotations

import os
import select
import struct
import subprocess
import time

import numpy as np

from rek.contracts import canonical_json, loads_strict, sha256_hex

PROTO2 = "rek.proto/2"
MAX_HEADER = 8 * 1024
MAX_PAYLOAD = 4 * 1024 * 1024
BUDGET_QUERIES = 24
BUDGET_ELEMENTS = 131072
BUDGET_SECONDS = 60.0
ERRORS = ("rejected", "budget_exhausted", "integrity")
INPUT_ORDER = ("x", "r", "w", "b")


class ProtoError(RuntimeError):
    pass


class QueryRejected(ProtoError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def write_frame(stream, header: dict, payload: bytes = b"") -> None:
    hb = canonical_json(header)
    if len(hb) > MAX_HEADER:
        raise ProtoError("header too large")
    stream.write(struct.pack(">I", len(hb)) + hb + payload)
    stream.flush()


def _read_exact(stream, n: int, deadline: float | None = None) -> bytes:
    buf = b""
    if deadline is None:
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                raise EOFError("stream closed")
            buf += chunk
        return buf
    fd = stream.fileno()
    while len(buf) < n:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("read deadline")
        ready, _, _ = select.select([fd], [], [], left)
        if not ready:
            raise TimeoutError("read deadline")
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("stream closed")
        buf += chunk
    return buf


def read_frame(stream, deadline: float | None = None) -> tuple[dict, bytes]:
    (hlen,) = struct.unpack(">I", _read_exact(stream, 4, deadline))
    if hlen > MAX_HEADER:
        raise ProtoError("header too large")
    header = loads_strict(_read_exact(stream, hlen, deadline))
    if not isinstance(header, dict):
        raise ProtoError("header must be an object")
    n = header.get("byte_count", 0)
    if type(n) is not int or n < 0 or n > MAX_PAYLOAD:
        raise ProtoError("bad byte_count")
    return header, (_read_exact(stream, n, deadline) if n else b"")


def tensor_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def tensor_entry(name: str, a: np.ndarray) -> dict:
    data = tensor_bytes(a)
    return {"name": name, "dtype": "float32", "shape": [int(s) for s in a.shape], "byte_count": len(data), "sha256": sha256_hex(data)}


def pack_tensors(tensors: list[tuple[str, np.ndarray]]) -> tuple[list[dict], bytes]:
    entries = [tensor_entry(n, a) for n, a in tensors]
    payload = b"".join(tensor_bytes(a) for _, a in tensors)
    return entries, payload


def unpack_tensors(entries, payload: bytes, allowed: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not isinstance(entries, list) or not entries:
        raise ProtoError("bad tensor list")
    out: dict[str, np.ndarray] = {}
    pos = 0
    for e in entries:
        if not isinstance(e, dict) or set(e) != {"name", "dtype", "shape", "byte_count", "sha256"}:
            raise ProtoError("bad tensor entry")
        name, shape = e["name"], e["shape"]
        if name not in allowed or name in out or e["dtype"] != "float32":
            raise ProtoError("bad tensor name or dtype")
        if not isinstance(shape, list) or not all(type(s) is int and s >= 1 for s in shape) or len(shape) not in (1, 2):
            raise ProtoError("bad shape")
        n = int(np.prod(shape)) * 4
        if e["byte_count"] != n or pos + n > len(payload):
            raise ProtoError("bad byte count")
        chunk = payload[pos:pos + n]
        if sha256_hex(chunk) != e["sha256"]:
            raise ProtoError("integrity")
        out[name] = np.frombuffer(chunk, dtype="<f4").reshape(shape).copy()
        pos += n
    if pos != len(payload):
        raise ProtoError("trailing payload")
    return out


READ_TIMEOUT = 30.0
MAX_RESTARTS = 3


class OracleClient2:
    def __init__(self, cmd: list[str], cwd=None, env=None, timeout: float = READ_TIMEOUT):
        self._cmd, self._cwd, self._env, self.timeout = list(cmd), cwd, env, timeout
        self.restarts = 0
        self._spawn()
        self._n = 0
        self._closed = False
        self._nonce = format(time.time_ns(), "x")[-10:] + format(os.getpid() % 65536, "x")
        self.queries_sent: dict[str, int] = {}

    def __enter__(self) -> "OracleClient2":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _spawn(self) -> None:
        self._proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=None if self._cwd is None else str(self._cwd), env=self._env)

    def restart(self) -> None:
        self._kill()
        self.restarts += 1
        self._spawn()

    def _kill(self) -> None:
        try:
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.wait(timeout=5)
        except Exception:
            pass
        for st in (self._proc.stdin, self._proc.stdout):
            try:
                st.close()
            except Exception:
                pass

    def raw(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        if self._proc.poll() is not None:
            raise ProtoError("worker not running")
        try:
            write_frame(self._proc.stdin, header, payload)
            return read_frame(self._proc.stdout, time.monotonic() + self.timeout)
        except TimeoutError as exc:
            self._kill()
            raise ProtoError("worker timeout") from exc
        except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
            raise ProtoError("worker closed") from exc

    def raw_retry(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        try:
            return self.raw(header, payload)
        except ProtoError as exc:
            if str(exc) not in ("worker not running", "worker closed", "worker timeout") or self.restarts >= MAX_RESTARTS:
                raise
            self.restart()
            return self.raw(header, payload)

    def next_id(self) -> str:
        self._n += 1
        return f"{self._nonce}.{self._n}"

    def _envelope(self, resp: dict, rid: str) -> None:
        if resp.get("rev") != PROTO2 or resp.get("request_id") != rid:
            raise ProtoError("bad response envelope")
        if resp.get("status") == "error":
            code = resp.get("error")
            raise QueryRejected(code if code in ERRORS else "rejected")
        if resp.get("status") != "ok":
            raise ProtoError("bad response status")

    def list_targets(self) -> list[str]:
        rid = self.next_id()
        resp, _ = self.raw_retry({"rev": PROTO2, "op": "list", "request_id": rid, "byte_count": 0})
        self._envelope(resp, rid)
        ids = resp.get("targets")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ProtoError("bad target list")
        return ids

    def describe(self, tid: str) -> dict:
        rid = self.next_id()
        resp, _ = self.raw_retry({"rev": PROTO2, "op": "describe", "request_id": rid, "target_id": tid, "byte_count": 0})
        self._envelope(resp, rid)
        c = resp.get("contract")
        if not isinstance(c, dict) or not isinstance(c.get("inputs"), list) or c.get("outputs") not in (["out"], ["out", "residual"]):
            raise ProtoError("bad contract")
        if "x" not in c["inputs"] or not set(c["inputs"]) <= set(INPUT_ORDER):
            raise ProtoError("bad contract inputs")
        return c

    def query(self, tid: str, inputs: dict[str, np.ndarray], outputs: list[str], request_id: str | None = None, order: list[str] | None = None) -> dict[str, np.ndarray]:
        rid = request_id or self.next_id()
        names = order or [n for n in INPUT_ORDER if n in inputs]
        entries, payload = pack_tensors([(n, inputs[n]) for n in names])
        header = {"rev": PROTO2, "op": "query", "request_id": rid, "target_id": tid, "inputs": entries, "byte_count": len(payload)}
        self.queries_sent[tid] = self.queries_sent.get(tid, 0) + 1
        resp, body = self.raw_retry(header, payload)
        self._envelope(resp, rid)
        if resp.get("byte_count") != len(body):
            raise ProtoError("bad response byte count")
        got = unpack_tensors(resp.get("outputs"), body, tuple(outputs))
        shape = tuple(inputs["x"].shape)
        if set(got) != set(outputs) or any(v.shape != shape for v in got.values()):
            raise ProtoError("response outputs do not match the contract")
        return got

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None:
                try:
                    self.raw({"rev": PROTO2, "op": "close", "request_id": self.next_id(), "byte_count": 0})
                except (ProtoError, ValueError):
                    pass
        finally:
            for s in (self._proc.stdin, self._proc.stdout):
                try:
                    s.close()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

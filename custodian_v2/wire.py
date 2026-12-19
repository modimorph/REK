"""Stdlib-only wire helpers for rek.proto/2: canonical JSON, strict parsing, framing, float32 packing and digests (copied, not imported, from the v1 contract)."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from array import array

REV = "rek.proto/2"
MAX_HEADER_BYTES = 8 * 1024
MAX_INPUT_BYTES = 64 * 4096 * 4
MAX_PAYLOAD_BYTES = 2 * MAX_INPUT_BYTES + 2 * 4096 * 4
ABS_BOUND = 4096.0
MAX_ROWS = 64
MAX_WIDTH = 4096
MAX_REQUEST_ID = 64
INPUT_NAMES = ("x", "r", "w", "b")
ERRORS = ("rejected", "budget_exhausted", "integrity")


class WireError(ValueError):
    pass


def _reject_constant(name):
    raise WireError("nonfinite constant")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise WireError("duplicate key")
        out[k] = v
    return out


def loads_strict(data):
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode("utf-8")
    return json.loads(data, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)


def _check_finite(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        raise WireError("nonfinite float")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise WireError("non-string key")
            _check_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_finite(v)


def canonical_json(obj) -> bytes:
    _check_finite(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def framed_digest(kind: str, parts) -> str:
    h = hashlib.sha256()
    kb = kind.encode("utf-8")
    h.update(struct.pack(">Q", len(kb)))
    h.update(kb)
    for p in parts:
        h.update(struct.pack(">Q", len(p)))
        h.update(p)
    return h.hexdigest()


def write_frame(stream, header: dict, payload: bytes = b"") -> None:
    hb = canonical_json(header)
    if len(hb) > MAX_HEADER_BYTES:
        raise WireError("header too large")
    stream.write(struct.pack(">I", len(hb)) + hb + payload)
    stream.flush()


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stream closed")
        buf += chunk
    return bytes(buf)


def read_header(stream) -> bytes:
    (hlen,) = struct.unpack(">I", read_exact(stream, 4))
    if hlen > MAX_HEADER_BYTES or hlen == 0:
        raise WireError("bad header length")
    return read_exact(stream, hlen)


def read_frame(stream):
    hb = read_header(stream)
    header = loads_strict(hb)
    if not isinstance(header, dict):
        raise WireError("header must be object")
    n = header.get("byte_count", 0)
    if type(n) is not int or n < 0 or n > MAX_PAYLOAD_BYTES:
        raise WireError("bad byte_count")
    return header, (read_exact(stream, n) if n else b"")


def f32_from_bytes(data: bytes) -> list:
    a = array("f")
    a.frombytes(data)
    if sys.byteorder != "little":
        a.byteswap()
    return list(a)


def to_f32(v: float) -> float:
    if v != v:
        return v
    if v in (math.inf, -math.inf):
        return v
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return math.inf if v > 0 else -math.inf


def f32_to_bytes(values) -> bytes:
    a = array("f", [to_f32(float(v)) for v in values])
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()

"""Framed stdio oracle worker (rek.proto/1): serves opaque targets under durable per-target budgets and keeps diagnostics in a private log."""
import fcntl
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from rek.contracts import (
    ELEMENT_CAP,
    PROTO_REV,
    QUERY_CAP,
    SOLVER_SECONDS_CAP,
    CONTRACT,
    ContractError,
    canonical_json,
    checked_byte_count,
    framed_digest,
    loads_strict,
    matrix_from_bytes,
    read_frame,
    sha256_hex,
    write_frame,
)

from custodian.manifest import load_manifest
from custodian.reference import apply_entry

PRIVATE_ROOT = Path(os.environ.get("REK_PRIVATE_ROOT") or ROOT / "private")
RID = re.compile(r"[A-Za-z0-9_.-]{1,64}")
QUERY_KEYS = {"rev", "op", "request_id", "target_id", "dtype", "shape", "byte_count", "sha256"}
OP_KEYS = {
    "list": {"rev", "op", "request_id", "byte_count"},
    "close": {"rev", "op", "request_id", "byte_count"},
    "describe": {"rev", "op", "request_id", "target_id", "byte_count"},
    "query": QUERY_KEYS,
}


def atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


class Worker:
    def __init__(self, state_dir: Path):
        self.private = Path(state_dir)
        self.dir = self.private / "worker"
        self.dir.mkdir(mode=0o700, exist_ok=True)
        (self.dir / "requests").mkdir(mode=0o700, exist_ok=True)
        self.lock_fd = os.open(self.dir / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.manifest = load_manifest(self.private)
        self.targets = self.manifest["targets"]
        self.order = list(self.manifest["order"])
        self.counters_path = self.dir / "counters.json"
        if self.counters_path.exists():
            self.counters = loads_strict(self.counters_path.read_bytes())
        else:
            self.counters = {}
        for tid in self.targets:
            self.counters.setdefault(tid, {"attempts": 0, "elements": 0, "first_ts": None})
        self.save_counters()

    def diag(self, text: str) -> None:
        with open(self.dir / "diagnostics.log", "a", encoding="utf-8") as f:
            f.write(f"{time.time():.3f} {text}\n")

    def save_counters(self) -> None:
        atomic_write(self.counters_path, canonical_json(self.counters))

    def _req_base(self, rid: str) -> Path:
        return self.dir / "requests" / sha256_hex(rid.encode())

    def lookup(self, rid: str):
        base = self._req_base(rid)
        meta = base.with_suffix(".json")
        if not meta.exists():
            return None
        rec = loads_strict(meta.read_bytes())
        payload = base.with_suffix(".bin").read_bytes() if rec["has_payload"] else b""
        return rec["digest"], rec["header"], payload

    def record(self, rid: str, digest: str, header: dict, payload: bytes) -> None:
        base = self._req_base(rid)
        if payload:
            atomic_write(base.with_suffix(".bin"), payload)
        atomic_write(base.with_suffix(".json"), canonical_json({"digest": digest, "header": header, "has_payload": bool(payload)}))

    @staticmethod
    def error(rid: str, code: str) -> tuple[dict, bytes]:
        return {"rev": PROTO_REV, "status": "error", "request_id": rid, "error": code, "byte_count": 0}, b""

    def handle(self, header: dict, payload: bytes):
        rid = header.get("request_id")
        rid_ok = isinstance(rid, str) and RID.fullmatch(rid) is not None
        echo = rid if rid_ok else ""
        op = header.get("op")
        tid = header.get("target_id")
        known = isinstance(tid, str) and tid in self.targets
        if op == "query" and known:
            return self.query(header, payload, tid, echo, rid_ok)
        if op not in OP_KEYS or op == "query":
            return (*self.error(echo, "rejected"), False)
        if set(header) != OP_KEYS[op] or header.get("rev") != PROTO_REV or not rid_ok or header["byte_count"] != 0 or payload:
            return (*self.error(echo, "rejected"), False)
        if op == "list":
            return {"rev": PROTO_REV, "status": "ok", "request_id": rid, "targets": self.order, "byte_count": 0}, b"", False
        if op == "close":
            return {"rev": PROTO_REV, "status": "ok", "request_id": rid, "byte_count": 0}, b"", True
        if not known:
            return (*self.error(echo, "rejected"), False)
        return {"rev": PROTO_REV, "status": "ok", "request_id": rid, "contract": CONTRACT.to_json(), "byte_count": 0}, b"", False

    def query(self, header, payload, tid, echo, rid_ok):
        digest = framed_digest("rek.req", [canonical_json(header), payload])
        if rid_ok:
            prev = self.lookup(echo)
            if prev is not None:
                if prev[0] == digest:
                    return prev[1], prev[2], False
                return (*self.error(echo, "integrity"), False)
        pending = self.counters[tid].get("pending", {}).get(sha256_hex(echo.encode())) if rid_ok else None
        if pending is not None:
            if pending != digest:
                return (*self.error(echo, "integrity"), False)
            resp, body = self.answer(header, payload, tid, echo)
            self.record(echo, digest, resp, body)
            return resp, body, False
        try:
            n = checked_byte_count(header.get("shape")) // 4
        except ContractError:
            n = 0
        st = self.counters[tid]
        now = time.time()
        denied = (
            st["attempts"] >= QUERY_CAP
            or st["elements"] + n > ELEMENT_CAP
            or (st["first_ts"] is not None and now - st["first_ts"] > SOLVER_SECONDS_CAP)
        )
        if denied:
            resp, body = self.error(echo, "budget_exhausted")
        else:
            st["attempts"] += 1
            st["elements"] += n
            if st["first_ts"] is None:
                st["first_ts"] = now
            if rid_ok:
                st.setdefault("pending", {})[sha256_hex(echo.encode())] = digest
            self.save_counters()
            resp, body = self.answer(header, payload, tid, echo)
        if rid_ok:
            self.record(echo, digest, resp, body)
        return resp, body, False

    def answer(self, header, payload, tid, echo):
        try:
            if set(header) != QUERY_KEYS or header["rev"] != PROTO_REV or header["dtype"] != "float32":
                raise ContractError("header")
            shape = header["shape"]
            n = checked_byte_count(shape)
            if header["byte_count"] != n or len(payload) != n:
                raise ContractError("byte count")
            x = matrix_from_bytes(payload, shape, header["sha256"])
            y = np.ascontiguousarray(apply_entry(self.targets[tid], x), dtype="<f4")
            body = y.tobytes()
            return {
                "rev": PROTO_REV,
                "status": "ok",
                "request_id": echo,
                "dtype": "float32",
                "shape": [int(y.shape[0]), int(y.shape[1])],
                "byte_count": len(body),
                "sha256": sha256_hex(body),
            }, body
        except ContractError as exc:
            self.diag(f"rejected {tid} {exc}")
        except Exception as exc:
            self.diag(f"internal {tid} {type(exc).__name__}")
        return self.error(echo, "rejected")


def main(argv) -> int:
    if len(argv) != 2 or argv[0] != "--run-id" or not RID.fullmatch(argv[1]):
        return 2
    try:
        worker = Worker(PRIVATE_ROOT / argv[1])
    except Exception:
        return 3
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    sys.stdout = sys.stderr
    while True:
        try:
            header, payload = read_frame(stdin)
        except EOFError:
            return 0
        except Exception as exc:
            worker.diag(f"framing {type(exc).__name__}")
            write_frame(stdout, worker.error("", "rejected")[0])
            return 4
        try:
            resp, body, stop = worker.handle(header, payload)
        except Exception as exc:
            worker.diag(f"handler {type(exc).__name__}")
            resp, body, stop = worker.error("", "rejected")[0], b"", False
        write_frame(stdout, resp, body)
        if stop:
            return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

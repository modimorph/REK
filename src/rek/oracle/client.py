"""Oracle client: spawns the framed stdio worker and exposes list, describe and query with strict response validation."""
from __future__ import annotations

import subprocess

import numpy as np

from rek.contracts import (
    PROTO_REV,
    ContractError,
    checked_byte_count,
    matrix_to_bytes,
    read_frame,
    sha256_hex,
    write_frame,
)


class OracleError(RuntimeError):
    pass


class QueryRejected(OracleError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class OracleClient:
    def __init__(self, cmd: list[str], cwd=None):
        self._proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=None if cwd is None else str(cwd),
        )
        self._n = 0
        self._closed = False

    def __enter__(self) -> "OracleClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def raw(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        if self._proc.poll() is not None:
            raise OracleError("worker not running")
        try:
            write_frame(self._proc.stdin, header, payload)
            return read_frame(self._proc.stdout)
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise OracleError("worker closed") from exc

    def _next_id(self) -> str:
        self._n += 1
        return f"c{self._n}"

    def _simple(self, op: str, **extra) -> dict:
        rid = self._next_id()
        resp, _ = self.raw({"rev": PROTO_REV, "op": op, "request_id": rid, "byte_count": 0, **extra})
        self._check_envelope(resp, rid)
        return resp

    @staticmethod
    def _check_envelope(resp: dict, rid: str) -> None:
        if resp.get("rev") != PROTO_REV or resp.get("request_id") != rid:
            raise OracleError("bad response envelope")
        if resp.get("status") == "error":
            raise QueryRejected(str(resp.get("error")))
        if resp.get("status") != "ok":
            raise OracleError("bad response status")

    def list_targets(self) -> list[str]:
        ids = self._simple("list").get("targets")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise OracleError("bad target list")
        return ids

    def describe(self, tid: str) -> dict:
        contract = self._simple("describe", target_id=tid).get("contract")
        if not isinstance(contract, dict):
            raise OracleError("bad contract")
        return contract

    def query(self, tid: str, x: np.ndarray, request_id: str) -> np.ndarray:
        payload = matrix_to_bytes(x)
        shape = [int(x.shape[0]), int(x.shape[1])]
        header = {
            "rev": PROTO_REV,
            "op": "query",
            "request_id": request_id,
            "target_id": tid,
            "dtype": "float32",
            "shape": shape,
            "byte_count": len(payload),
            "sha256": sha256_hex(payload),
        }
        resp, body = self.raw(header, payload)
        self._check_envelope(resp, request_id)
        try:
            ok = (
                resp.get("dtype") == "float32"
                and resp.get("shape") == shape
                and resp.get("byte_count") == checked_byte_count(shape) == len(body)
                and resp.get("sha256") == sha256_hex(body)
            )
        except ContractError:
            ok = False
        if not ok:
            raise OracleError("response failed validation")
        y = np.frombuffer(body, dtype="<f4").reshape(shape[0], shape[1]).copy()
        if not np.all(np.isfinite(y)):
            raise OracleError("nonfinite response")
        return y

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None:
                try:
                    self._simple("close")
                except (OracleError, ValueError):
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

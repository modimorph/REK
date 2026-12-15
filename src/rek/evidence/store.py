"""Run bundle storage: atomic writes, a hash-chained event log, digest-addressed artifacts, run state machine and manifest."""
from __future__ import annotations

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rek.contracts import (
    IntegrityError,
    canonical_json,
    framed_digest,
    loads_strict,
    record_digest,
    sha256_hex,
)

EVENT_SCHEMA = "rek.event/1"
RUN_SCHEMA = "rek.run/1"
STATES = (
    "CREATED",
    "PREFLIGHT",
    "DEVELOPMENT",
    "FROZEN",
    "DISCOVERING",
    "SEALED",
    "EVALUATING",
    "BENCHMARKING",
    "REPORTED",
)
TERMINAL_BAD = ("INTERRUPTED", "INVALID")
MANIFEST_EXCLUDE = {"manifest.json", ".lock"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def atomic_write_json(path: Path, obj: Any, pretty: bool = True) -> None:
    if pretty:
        loads_strict(canonical_json(obj))
        data = json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False).encode() + b"\n"
    else:
        data = canonical_json(obj)
    atomic_write_bytes(path, data)


def read_json(path: Path) -> Any:
    return loads_strict(Path(path).read_bytes())


def append_jsonl(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(obj) + b"\n"
    with open(path, "ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path, repair: bool = False) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    out = []
    tail_bad = False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(loads_strict(line))
        except Exception:
            if i == len(lines) - 1 or all(not x.strip() for x in lines[i + 1:]):
                tail_bad = True
                break
            raise IntegrityError(f"corrupt record in {path.name} line {i + 1}")
    if tail_bad and repair:
        diag = path.with_name(path.name + f".partial.{int(time.time())}")
        diag.write_bytes(raw)
        good = b"".join(canonical_json(r) + b"\n" for r in out)
        atomic_write_bytes(path, good)
    elif tail_bad:
        raise IntegrityError(f"partial trailing record in {path.name}")
    return out


class RunStore:
    def __init__(self, root: Path, actor: str = "coordinator"):
        self.root = Path(root)
        self.actor = actor
        self._lock_fd = None
        self._t0 = time.monotonic()

    def p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def lock(self) -> "RunStore":
        self.root.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.p(".lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise IntegrityError("another writer holds the run lock")
        self._lock_fd = fd
        self.events(repair=True)
        return self

    def unlock(self) -> None:
        if self._lock_fd is not None:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    def __enter__(self) -> "RunStore":
        return self.lock()

    def __exit__(self, *exc) -> None:
        self.unlock()

    def events(self, repair: bool = False) -> list[dict]:
        return read_jsonl(self.p("events.jsonl"), repair=repair)

    def event(self, event_type: str, subject: str = "", status: str = "ok", evidence_ids: list[str] | None = None, **extra: Any) -> dict:
        prev = self.events()
        seq = prev[-1]["seq"] + 1 if prev else 0
        prev_digest = prev[-1]["digest"] if prev else ""
        rec = {
            "schema": EVENT_SCHEMA,
            "run_id": self.root.name,
            "seq": seq,
            "utc": utc_now(),
            "elapsed_ms": int((time.monotonic() - self._t0) * 1000),
            "actor": self.actor,
            "event_type": event_type,
            "subject": subject,
            "status": status,
            "evidence_ids": list(evidence_ids or []),
            "prev_digest": prev_digest,
        }
        if extra:
            rec["extra"] = extra
        rec["digest"] = record_digest("rek.event", rec)
        append_jsonl(self.p("events.jsonl"), rec)
        return rec

    def verify_chain(self) -> dict:
        evs = self.events()
        prev = ""
        for i, e in enumerate(evs):
            if e.get("seq") != i:
                return {"ok": False, "reason": f"sequence gap at {i}"}
            if e.get("prev_digest") != prev:
                return {"ok": False, "reason": f"broken chain at seq {i}"}
            if record_digest("rek.event", e) != e.get("digest"):
                return {"ok": False, "reason": f"event digest mismatch at seq {i}"}
            prev = e["digest"]
        return {"ok": True, "events": len(evs), "head": prev}

    def put_artifact(self, data: bytes, name: str) -> str:
        d = sha256_hex(data)
        path = self.p("artifacts", d, name)
        if path.exists():
            if sha256_hex(path.read_bytes()) != d:
                raise IntegrityError(f"artifact {d} changed on disk")
        else:
            atomic_write_bytes(path, data)
        return d

    def run_json(self) -> dict:
        return read_json(self.p("run.json")) if self.p("run.json").exists() else {}

    def state(self) -> str:
        return self.run_json().get("state", "CREATED")

    def set_state(self, new: str, **fields: Any) -> None:
        rj = self.run_json()
        old = rj.get("state", "CREATED")
        if new not in STATES and new not in TERMINAL_BAD:
            raise IntegrityError(f"unknown state {new}")
        if new in STATES and old in STATES and STATES.index(new) < STATES.index(old):
            raise IntegrityError(f"state cannot move back from {old} to {new}")
        if old in TERMINAL_BAD and new not in TERMINAL_BAD:
            raise IntegrityError(f"run is {old}")
        rj.setdefault("schema", RUN_SCHEMA)
        rj.setdefault("run_id", self.root.name)
        rj.setdefault("created_utc", utc_now())
        rj["state"] = new
        rj.setdefault("history", []).append({"state": new, "utc": utc_now()})
        rj.update(fields)
        atomic_write_json(self.p("run.json"), rj)
        self.event("state", subject=new, status="ok", previous=old)

    def require_state(self, *allowed: str) -> None:
        s = self.state()
        if s not in allowed:
            raise IntegrityError(f"run state {s} not in {allowed}")

    def build_manifest(self) -> dict:
        files = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if rel in MANIFEST_EXCLUDE or rel.startswith("replay/") or path.name.startswith(".") or ".partial." in path.name:
                continue
            files[rel] = {"sha256": sha256_hex(path.read_bytes()), "bytes": path.stat().st_size}
        man = {"schema": "rek.manifest/1", "run_id": self.root.name, "utc": utc_now(), "files": files}
        man["root"] = framed_digest("rek.manifest", [canonical_json({"run_id": man["run_id"], "files": files})])
        atomic_write_json(self.p("manifest.json"), man)
        return man

    def verify_manifest(self) -> dict:
        if not self.p("manifest.json").exists():
            return {"ok": False, "reason": "manifest missing"}
        man = read_json(self.p("manifest.json"))
        bad = []
        for rel, meta in man["files"].items():
            path = self.p(rel)
            if not path.exists():
                bad.append({"file": rel, "reason": "missing"})
            elif sha256_hex(path.read_bytes()) != meta["sha256"]:
                bad.append({"file": rel, "reason": "changed"})
        root = framed_digest("rek.manifest", [canonical_json({"run_id": man["run_id"], "files": man["files"]})])
        if root != man.get("root"):
            bad.append({"file": "manifest.json", "reason": "root mismatch"})
        return {"ok": not bad, "root": man.get("root"), "problems": bad, "files": len(man["files"])}

"""Explicit integrity checks for a run bundle: event chain, seal and manifest audit, each failure carrying a stable code."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from rek.contracts import IntegrityError, canonical_json, framed_digest, loads_strict, record_digest, sha256_hex

MANIFEST_EXCLUDE = {"manifest.json", ".lock"}

CODES = (
    "EVENTS_MISSING",
    "EVENTS_TRUNCATED",
    "EVENTS_CORRUPT_RECORD",
    "CHAIN_SEQUENCE_GAP",
    "CHAIN_BROKEN_LINK",
    "CHAIN_DIGEST_MISMATCH",
    "SEAL_MISSING",
    "SEAL_UNREADABLE",
    "SEAL_DIGEST_MISMATCH",
    "SEAL_DECISIONS_DIFFER",
    "ARTIFACT_MODIFIED",
    "ARTIFACT_MISSING",
    "MANIFEST_UNREADABLE",
    "MANIFEST_ROOT_MISMATCH",
    "MANIFEST_FILE_MODIFIED",
    "MANIFEST_FILE_MISSING",
    "MANIFEST_FILE_EXTRA",
    "MANIFEST_FILE_RENAMED",
    "REPLAY_EVIDENCE_UNREADABLE",
    "MANIFEST_MISSING",
    "BUNDLE_SYMLINK",
    "ANCHOR_SEAL_MISMATCH",
    "ANCHOR_RESULTS_MISMATCH",
    "ANCHOR_REPORT_MISMATCH",
    "ANCHOR_UNREADABLE",
    "REPLAY_RECORD_MODIFIED",
    "REPLAY_VECTORS_MISSING",
    "ANCHOR_PINNED_MISMATCH",
    "ANCHOR_CHAIN_TRUNCATED",
    "RUN_ID_MISMATCH",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def is_manifest_member(rel: str) -> bool:
    return not (rel in MANIFEST_EXCLUDE or rel.startswith("replay/"))


def walk_bundle(root: Path) -> tuple[dict[str, Path], list[str]]:
    root = Path(root)
    members: dict[str, Path] = {}
    links: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in sorted(dirnames + filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                links.append(rel)
            elif path.is_file() and is_manifest_member(rel):
                members[rel] = path
    return dict(sorted(members.items())), sorted(links)


def manifest_members(root: Path) -> dict[str, Path]:
    return walk_bundle(root)[0]


def manifest_root(run_id: str, files: dict) -> str:
    return framed_digest("rek.manifest", [canonical_json({"run_id": run_id, "files": files})])


def failure(code: str, detail: str, **extra) -> dict:
    assert code in CODES, code
    return {"code": code, "detail": detail, **extra}


def check_chain(run: Path, allow_missing: bool = False) -> dict:
    path = Path(run) / "events.jsonl"
    if not path.exists():
        if allow_missing:
            return {"ok": True, "events": 0, "head": "", "failures": []}
        return {"ok": False, "failures": [failure("EVENTS_MISSING", "events.jsonl is missing")]}
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    events = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            events.append(loads_strict(line))
        except Exception:
            trailing = all(not x.strip() for x in lines[i + 1:])
            code = "EVENTS_TRUNCATED" if trailing and not raw.endswith(b"\n") else "EVENTS_CORRUPT_RECORD"
            return {"ok": False, "events": len(events), "failures": [failure(code, f"unparseable record at line {i + 1} of events.jsonl after {len(events)} good records", line=i + 1)]}
    prev = ""
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            return {"ok": False, "failures": [failure("EVENTS_CORRUPT_RECORD", f"record {i} is not an object", seq=i)]}
        if e.get("seq") != i:
            return {"ok": False, "failures": [failure("CHAIN_SEQUENCE_GAP", f"expected seq {i}, found {e.get('seq')}", seq=i)]}
        if e.get("prev_digest") != prev:
            return {"ok": False, "failures": [failure("CHAIN_BROKEN_LINK", f"prev_digest does not match record {i - 1}", seq=i)]}
        if record_digest("rek.event", e) != e.get("digest"):
            return {"ok": False, "failures": [failure("CHAIN_DIGEST_MISMATCH", f"record {i} digest does not match its content", seq=i)]}
        prev = e["digest"]
    return {"ok": True, "events": len(events), "head": prev, "failures": []}


def check_seal(run: Path) -> dict:
    run = Path(run)
    path = run / "commitments" / "seal.json"
    if not path.exists():
        return {"ok": False, "reason": "seal missing", "problems": ["seal missing"], "failures": [failure("SEAL_MISSING", "commitments/seal.json is missing")]}
    try:
        seal = loads_strict(path.read_bytes())
        if not isinstance(seal, dict):
            raise ValueError("not an object")
    except Exception as e:
        return {"ok": False, "reason": "seal unreadable", "problems": ["seal unreadable"], "failures": [failure("SEAL_UNREADABLE", f"commitments/seal.json cannot be parsed: {type(e).__name__}")]}
    fails = []
    if record_digest("rek.seal", seal) != seal.get("digest"):
        fails.append(failure("SEAL_DIGEST_MISMATCH", "seal digest does not match its content"))
    on_disk = {p.stem: sha256_hex(p.read_bytes()) for p in sorted((run / "decisions").glob("*.json"))}
    sealed = seal.get("predictions") or {}
    for tid in sorted(set(on_disk) | set(sealed)):
        if on_disk.get(tid) != sealed.get(tid):
            state = "missing" if tid not in on_disk else ("unsealed" if tid not in sealed else "changed")
            fails.append(failure("SEAL_DECISIONS_DIFFER", f"decision {tid} {state}", target=tid))
    for tid, art in sorted((seal.get("artifacts") or {}).items()):
        for kind, digest in sorted(art.items()):
            if digest is None:
                continue
            files = list((run / "artifacts" / digest).glob("*"))
            if not files:
                fails.append(failure("ARTIFACT_MISSING", f"{kind} artifact of {tid} is missing", target=tid, kind=kind))
            elif len(files) != 1 or sha256_hex(files[0].read_bytes()) != digest:
                fails.append(failure("ARTIFACT_MODIFIED", f"{kind} artifact of {tid} does not match its sealed digest", target=tid, kind=kind))
    return {"ok": not fails, "problems": [f["detail"] for f in fails], "digest": seal.get("digest"), "failures": fails}


def audit_manifest(run: Path) -> dict:
    run = Path(run)
    path = run / "manifest.json"
    if not path.exists():
        return {"ok": None, "status": "not_built", "missing": [], "modified": [], "extra": [], "renamed": [], "failures": []}
    try:
        man = loads_strict(path.read_bytes())
        files = man["files"]
        run_id = man["run_id"]
        if not isinstance(files, dict) or not isinstance(run_id, str):
            raise ValueError("files is not an object")
        for rel, meta in files.items():
            parts = Path(rel).parts if isinstance(rel, str) else ()
            if not parts or Path(rel).is_absolute() or ".." in parts or not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str):
                raise ValueError("malformed file entry")
    except Exception as e:
        return {"ok": False, "status": "unreadable", "missing": [], "modified": [], "extra": [], "renamed": [], "failures": [failure("MANIFEST_UNREADABLE", f"manifest.json cannot be parsed: {type(e).__name__}")]}
    members, links = walk_bundle(run)
    missing, modified = [], []
    for rel, meta in sorted(files.items()):
        p = run / rel
        if p.is_symlink():
            continue
        if rel not in members and not p.is_file():
            missing.append({"file": rel, "sha256": meta.get("sha256")})
        elif sha256_hex(p.read_bytes()) != meta.get("sha256"):
            modified.append({"file": rel, "expected": meta.get("sha256"), "found": sha256_hex(p.read_bytes())})
    extra = []
    for rel, p in sorted(members.items()):
        if rel not in files:
            extra.append({"file": rel, "sha256": sha256_hex(p.read_bytes())})
    renamed = []
    by_hash = {m["sha256"]: m for m in missing}
    for e in list(extra):
        m = by_hash.get(e["sha256"])
        if m is not None and m in missing:
            renamed.append({"from": m["file"], "to": e["file"], "sha256": e["sha256"]})
            missing.remove(m)
            extra.remove(e)
    fails = [failure("BUNDLE_SYMLINK", f"{rel} is a symbolic link", file=rel) for rel in links]
    fails += [failure("MANIFEST_FILE_MISSING", f"{m['file']} is listed in the manifest but absent", file=m["file"]) for m in missing]
    fails += [failure("MANIFEST_FILE_MODIFIED", f"{m['file']} differs from the manifest digest", file=m["file"]) for m in modified]
    fails += [failure("MANIFEST_FILE_EXTRA", f"{m['file']} is present but not in the manifest", file=m["file"]) for m in extra]
    fails += [failure("MANIFEST_FILE_RENAMED", f"{m['from']} was renamed to {m['to']}", **{"from": m["from"], "to": m["to"]}) for m in renamed]
    root = manifest_root(run_id, files)
    if root != man.get("root"):
        fails.append(failure("MANIFEST_ROOT_MISMATCH", "manifest root does not match its file table"))
    return {
        "ok": not fails,
        "status": "verified" if not fails else "failed",
        "root": man.get("root"),
        "files": len(files),
        "missing": missing,
        "modified": modified,
        "extra": extra,
        "renamed": renamed,
        "problems": [f["detail"] for f in fails],
        "failures": fails,
    }


def _read_events(run: Path) -> list[dict]:
    return [loads_strict(x) for x in (Path(run) / "events.jsonl").read_bytes().split(b"\n") if x.strip()]


def chain_run_id(run: Path):
    try:
        first = next(x for x in (Path(run) / "events.jsonl").read_bytes().split(b"\n") if x.strip())
        rid = loads_strict(first).get("run_id")
        return rid if isinstance(rid, str) and rid else None
    except Exception:
        return None


def load_pinned() -> dict:
    path = PROJECT_ROOT / "anchors" / "pinned.json"
    return loads_strict(path.read_bytes()) if path.is_file() else {}


def check_pinned(run: Path, rid) -> list[dict]:
    pin = load_pinned().get(rid)
    if pin is None:
        return []
    run = Path(run)
    fails = []
    lines = [x for x in (run / "events.jsonl").read_bytes().split(b"\n") if x.strip()] if (run / "events.jsonl").is_file() else []
    n = pin["events_count"]
    try:
        head_ok = len(lines) >= n and loads_strict(lines[n - 1]).get("digest") == pin["events_head"]
    except Exception:
        head_ok = False
    if not head_ok:
        fails.append(failure("ANCHOR_PINNED_MISMATCH", f"event chain does not contain the pinned head of {rid} at event {n}"))
    mp = run / "manifest.json"
    if mp.is_file():
        try:
            man = loads_strict(mp.read_bytes())
            same = man.get("root") == pin["manifest_root"] and len(man.get("files") or {}) == pin["manifest_files"]
        except Exception:
            same = False
        if not same:
            fails.append(failure("ANCHOR_PINNED_MISMATCH", f"manifest of {rid} differs from the pinned root"))
    return fails


def check_anchors(run: Path, private: Path | None = None) -> dict:
    run = Path(run)
    rid = chain_run_id(run) or run.name
    pinned = check_pinned(run, rid)
    is_pinned = rid in load_pinned()
    private = Path(private) if private else PROJECT_ROOT / "private" / rid
    cli = PROJECT_ROOT / "custodian" / "cli.py"
    if not private.is_dir() or not cli.is_file():
        return {"status": "failed" if pinned else ("anchored" if is_pinned else "unanchored"), "pinned": is_pinned, "failures": pinned, "report_receipts": 0, "pending_intent": False}
    p = subprocess.run([sys.executable, "-I", str(cli), "anchors", "--private", str(private), "--run", str(run)], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
        problems = out["problems"]
    except Exception:
        return {"status": "failed", "pinned": is_pinned, "failures": pinned + [failure("ANCHOR_UNREADABLE", "custodian anchor check printed no usable result")], "report_receipts": 0, "pending_intent": False}
    fails = pinned + [failure(x["code"], x["detail"]) for x in problems]
    return {"status": "failed" if fails else "anchored", "pinned": is_pinned, "failures": fails, "report_receipts": out.get("report_receipts", 0), "pending_intent": bool(out.get("pending_intent")), "pending_plan": out.get("pending_plan"), "seal_receipt": out.get("seal_receipt"), "results_receipt": out.get("results_receipt")}


def bound_replay_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("event_type") == "replay_recorded" and e.get("status") == "ok"]


def check_replay_records(run: Path, events: list[dict]) -> list[dict]:
    fails = []
    for e in bound_replay_events(events):
        path = Path(run) / "replay" / str(e.get("subject"))
        digest = (e.get("evidence_ids") or [None])[0]
        if path.is_symlink() or not path.is_file() or sha256_hex(path.read_bytes()) != digest:
            fails.append(failure("REPLAY_RECORD_MODIFIED", f"replay record {e.get('subject')} does not match the digest in event {e.get('seq')}", seq=e.get("seq")))
    return fails


def bound_replay(run: Path) -> dict:
    run = Path(run)
    if not check_chain(run)["ok"]:
        return {}
    bound = bound_replay_events(_read_events(run))
    if not bound or check_replay_records(run, bound[-1:]):
        return {}
    return loads_strict((run / "replay" / bound[-1]["subject"]).read_bytes())


def verify_bundle(run: Path, private: Path | None = None, allow_seal_refused: bool = False) -> dict:
    run = Path(run)
    chain = check_chain(run)
    events = _read_events(run) if chain["ok"] else []
    seal = check_seal(run)
    audit = audit_manifest(run)
    anchors = check_anchors(run, private)
    if not seal["ok"] and seal["failures"][0]["code"] == "SEAL_MISSING" and chain["ok"] and not anchors.get("seal_receipt"):
        seal_failed = any(e.get("event_type") == "seal_failed" for e in events)
        was_sealed = any(e.get("event_type") == "seal" for e in events)
        if not was_sealed and (not seal_failed or allow_seal_refused):
            seal = {"ok": True, "failures": [], "problems": [], "present": False, "refused": seal_failed}
    fails = chain["failures"] + seal["failures"] + audit["failures"] + anchors["failures"]
    if chain["ok"]:
        fails += check_replay_records(run, events)
    rid = chain_run_id(run)
    if chain["ok"] and rid is not None:
        man_rid = None
        if audit["status"] in ("verified", "failed"):
            try:
                man_rid = loads_strict((run / "manifest.json").read_bytes()).get("run_id")
            except Exception:
                man_rid = None
        if run.name != rid or (man_rid is not None and man_rid != rid):
            fails.append(failure("RUN_ID_MISMATCH", f"directory {run.name}, chain run_id {rid} and manifest run_id {man_rid} must be identical"))
    reported = any(e.get("event_type") == "report" for e in events) or anchors["report_receipts"] > 0
    if audit["status"] == "not_built" and reported and not any(f["code"] == "MANIFEST_MISSING" for f in fails):
        fails.append(failure("MANIFEST_MISSING", "manifest.json is missing although the run recorded or anchored a report step"))
    return {"ok": not fails, "chain": chain, "seal": seal, "manifest": audit, "anchors": anchors, "failures": fails, "manifest_status": audit["status"]}


def raise_first(report: dict) -> None:
    fails = report.get("failures") or []
    if fails:
        raise IntegrityError(f"{fails[0]['code']}: {fails[0]['detail']}")

"""Custodian-side private ledger: write-once seal and evaluation receipts, private copies of judged results and a result-file receipt, so no solver-writable run file is trusted."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from rek.contracts import canonical_json, loads_strict, sha256_hex

from custodian.manifest import write_private

RECEIPTS = "receipts"
JUDGED = "judged"


def _subdir(private, name: str) -> Path:
    d = Path(private) / name
    d.mkdir(mode=0o700, exist_ok=True)
    return d


def write_once(private, name: str, obj: dict) -> None:
    write_private(_subdir(private, RECEIPTS) / f"{name}.json", canonical_json(obj))


def replace_receipt(private, name: str, obj: dict) -> None:
    path = _subdir(private, RECEIPTS) / f"{name}.json"
    tmp = path.with_name("." + path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(canonical_json(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_receipt(private, name: str):
    path = Path(private) / RECEIPTS / f"{name}.json"
    return loads_strict(path.read_bytes()) if path.is_file() else None


def seal_fingerprint(run) -> dict:
    raw = (Path(run) / "commitments" / "seal.json").read_bytes()
    seal = loads_strict(raw)
    return {"seal_digest": seal.get("digest"), "seal_file_sha256": sha256_hex(raw)}


def receipt_seal(private, run) -> dict:
    fp = seal_fingerprint(run)
    existing = read_receipt(private, "seal")
    if existing is not None:
        if existing != fp:
            raise FileExistsError("seal receipt already exists with a different seal")
        return {"ok": True, "already_present": True, "seal_digest": fp["seal_digest"]}
    write_once(private, "seal", fp)
    return {"ok": True, "already_present": False, "seal_digest": fp["seal_digest"]}


def check_seal_receipt(private, run) -> dict:
    receipt = read_receipt(private, "seal")
    if receipt is None:
        return {"ok": False, "problems": ["seal receipt missing"]}
    try:
        fp = seal_fingerprint(run)
    except Exception:
        return {"ok": False, "problems": ["seal unreadable"]}
    problems = []
    if fp["seal_digest"] != receipt["seal_digest"]:
        problems.append("seal digest differs from receipt")
    if fp["seal_file_sha256"] != receipt["seal_file_sha256"]:
        problems.append("seal file differs from receipt")
    return {"ok": not problems, "problems": problems}


def start_evaluation(private, run, resuming: bool) -> dict:
    fp = seal_fingerprint(run)
    existing = read_receipt(private, "evaluation_started")
    if existing is None:
        write_once(private, "evaluation_started", {**fp, "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        return {"ok": True, "resumed": False}
    if resuming and existing.get("seal_digest") == fp["seal_digest"] and existing.get("seal_file_sha256") == fp["seal_file_sha256"]:
        return {"ok": True, "resumed": True}
    return {"ok": False, "error": "evaluation_already_started"}


def agg_hash(agg: dict) -> str:
    return hashlib.sha256(json.dumps(agg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _judged_path(private, kind: str, tid: str) -> Path:
    return _subdir(private, JUDGED) / f"{kind}_{tid}.json"


def store_result(private, kind: str, tid: str, artifact_digest, agg: dict) -> None:
    path = _judged_path(private, kind, tid)
    tmp = path.with_name("." + path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"artifact": artifact_digest, "sha256": agg_hash(agg), "agg": agg}, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_result(private, kind: str, tid: str, artifact_digest):
    path = Path(private) / JUDGED / f"{kind}_{tid}.json"
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec["artifact"] != artifact_digest or rec["sha256"] != agg_hash(rec["agg"]):
            return None
        return rec["agg"]
    except Exception:
        return None


def run_copy_matches(path: Path, agg: dict) -> bool:
    try:
        return agg_hash(json.loads(Path(path).read_text(encoding="utf-8"))) == agg_hash(agg)
    except Exception:
        return False


def file_sha(path: Path):
    return sha256_hex(Path(path).read_bytes()) if Path(path).is_file() else None


def receipt_results(private, run) -> dict:
    run = Path(run)
    gpu_files = {}
    for p in sorted((run / "checks" / "gpu_results").glob("*.json")):
        agg = load_result_any(private, "gpu", p.stem)
        if agg is not None and run_copy_matches(p, agg):
            gpu_files[p.stem] = file_sha(p)
    rec = {"targets_sha256": file_sha(run / "results" / "targets.json"), "gpu_results": gpu_files}
    replace_receipt(private, "results", rec)
    return rec


def load_result_any(private, kind: str, tid: str):
    path = Path(private) / JUDGED / f"{kind}_{tid}.json"
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        return rec["agg"] if rec["sha256"] == agg_hash(rec["agg"]) else None
    except Exception:
        return None


def verify_results(private, run) -> dict:
    run = Path(run)
    rec = read_receipt(private, "results")
    if rec is None:
        return {"ok": False, "problems": ["results receipt missing"]}
    problems = []
    if file_sha(run / "results" / "targets.json") != rec["targets_sha256"]:
        problems.append("targets.json differs from receipt")
    on_disk = {p.stem: file_sha(p) for p in sorted((run / "checks" / "gpu_results").glob("*.json"))}
    if on_disk != rec["gpu_results"]:
        problems.append("gpu_results differ from receipt")
    return {"ok": not problems, "problems": problems}

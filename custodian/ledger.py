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


def _chain_position(run) -> dict:
    path = Path(run) / "events.jsonl"
    lines = [x for x in path.read_bytes().split(b"\n") if x.strip()] if path.is_file() else []
    if not lines:
        return {}
    return {"events_count": len(lines), "events_head": loads_strict(lines[-1])["digest"]}


def _manifest_root(run_id: str, files: dict) -> str:
    from rek.contracts import framed_digest

    return framed_digest("rek.manifest", [canonical_json({"run_id": run_id, "files": files})])


def _intent_names(private) -> list:
    d = Path(private) / RECEIPTS
    return sorted(p.stem for p in d.glob("intent_*.json")) if d.is_dir() else []


def receipt_report_intent(private, run, plan_path) -> dict:
    run = Path(run)
    seal = check_seal_receipt(private, run)
    if not seal["ok"]:
        return {"ok": False, "error": "seal_receipt_mismatch", "problems": seal["problems"]}
    plan = loads_strict(Path(plan_path).read_bytes())
    if _manifest_root(plan["run_id"], plan["files"]) != plan["manifest_root"]:
        return {"ok": False, "error": "plan_root_mismatch"}
    pos = _chain_position(run)
    name = f"intent_{len(_intent_names(private)) + 1:04d}"
    write_once(private, name, {**pos, "run_id": plan["run_id"], "manifest_root": plan["manifest_root"], "manifest_files": plan["files"]})
    return {"ok": True, "receipt": name, **pos}


def receipt_results(private, run) -> dict:
    run = Path(run)
    gpu_files = {}
    for p in sorted((run / "checks" / "gpu_results").glob("*.json")):
        agg = load_result_any(private, "gpu", p.stem)
        if agg is not None and run_copy_matches(p, agg):
            gpu_files[p.stem] = file_sha(p)
    rec = {"targets_sha256": file_sha(run / "results" / "targets.json"), "gpu_results": gpu_files, **_chain_position(run)}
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


def _report_names(private) -> list:
    d = Path(private) / RECEIPTS
    return sorted(p.stem for p in d.glob("report_*.json")) if d.is_dir() else []


def _events_head(run, count: int):
    path = Path(run) / "events.jsonl"
    if not path.is_file():
        return None
    lines = [x for x in path.read_bytes().split(b"\n") if x.strip()]
    if len(lines) < count or count < 1:
        return None
    try:
        return loads_strict(lines[count - 1]).get("digest")
    except Exception:
        return None


def receipt_report(private, run) -> dict:
    run = Path(run)
    seal = check_seal_receipt(private, run)
    if not seal["ok"]:
        return {"ok": False, "error": "seal_receipt_mismatch", "problems": seal["problems"]}
    raw = (run / "manifest.json").read_bytes()
    man = loads_strict(raw)
    lines = [x for x in (run / "events.jsonl").read_bytes().split(b"\n") if x.strip()]
    rec = {
        "manifest_root": man["root"],
        "manifest_file_sha256": sha256_hex(raw),
        "events_count": len(lines),
        "events_head": loads_strict(lines[-1])["digest"],
    }
    intents = _intent_names(private)
    if intents:
        latest = read_receipt(private, intents[-1])
        if latest.get("manifest_root") and latest["manifest_root"] != man["root"]:
            return {"ok": False, "error": "manifest_differs_from_intent", "problems": [f"manifest root differs from {intents[-1]}"]}
        rec["intent"] = intents[-1]
    name = f"report_{len(_report_names(private)) + 1:04d}"
    write_once(private, name, rec)
    return {"ok": True, "receipt": name, **rec}


def check_anchors(private, run) -> dict:
    run = Path(run)
    problems = []

    def bad(code, detail):
        problems.append({"code": code, "detail": detail})

    seal_receipt = read_receipt(private, "seal")
    seal_exists = (run / "commitments" / "seal.json").is_file()
    if seal_receipt is None:
        if seal_exists:
            bad("ANCHOR_SEAL_MISMATCH", "seal.json exists but the custodian holds no seal receipt")
    elif not seal_exists:
        bad("ANCHOR_SEAL_MISMATCH", "seal.json is missing but the custodian holds a seal receipt")
    else:
        for p in check_seal_receipt(private, run)["problems"]:
            bad("ANCHOR_SEAL_MISMATCH", p)
    results_receipt = read_receipt(private, "results")
    if results_receipt is not None:
        for p in verify_results(private, run)["problems"]:
            bad("ANCHOR_RESULTS_MISMATCH", p)
    if results_receipt is not None and results_receipt.get("events_head"):
        if _events_head(run, results_receipt["events_count"]) != results_receipt["events_head"]:
            bad("ANCHOR_CHAIN_TRUNCATED", "event chain does not contain the head recorded in the results receipt (events were removed or rewritten)")
    intents = _intent_names(private)
    for name in intents:
        rec = read_receipt(private, name)
        if _events_head(run, rec["events_count"]) != rec["events_head"]:
            bad("ANCHOR_REPORT_MISMATCH", f"event chain does not contain the head recorded in {name}")
    names = _report_names(private)
    for name in names:
        rec = read_receipt(private, name)
        if _events_head(run, rec["events_count"]) != rec["events_head"]:
            bad("ANCHOR_REPORT_MISMATCH", f"event chain does not contain the head recorded in {name}")
    used = set()
    for name in names:
        rr = read_receipt(private, name)
        if rr.get("intent"):
            used.add(rr["intent"])
            ir = read_receipt(private, rr["intent"])
            if ir.get("manifest_root") and ir["manifest_root"] != rr["manifest_root"]:
                bad("ANCHOR_REPORT_MISMATCH", f"{name} manifest root differs from {rr['intent']}")
    pending = intents[-1] if intents and intents[-1] not in used else None
    pending_plan = None
    if pending:
        ir = read_receipt(private, pending)
        pending_plan = {"intent": pending, "run_id": ir.get("run_id"), "manifest_root": ir.get("manifest_root"), "files": ir.get("manifest_files")}
    if names:
        rec = read_receipt(private, names[-1])
        path = run / "manifest.json"
        if not path.is_file():
            bad("MANIFEST_MISSING", f"manifest.json is missing but the custodian holds {names[-1]}")
        elif sha256_hex(path.read_bytes()) != rec["manifest_file_sha256"]:
            bad("ANCHOR_REPORT_MISMATCH", f"manifest.json differs from {names[-1]}")
    return {"ok": not problems, "problems": problems, "seal_receipt": seal_receipt is not None, "results_receipt": results_receipt is not None, "report_receipts": len(names), "pending_intent": pending is not None, "pending_plan": pending_plan}

"""Solver and prediction commitments: hash the solver tree before discovery and seal every decision and emitted artifact before validation."""
from __future__ import annotations

from pathlib import Path

from rek.contracts import IntegrityError, canonical_json, framed_digest, record_digest, sha256_hex
from rek.evidence.store import atomic_write_json, read_json

PROJECT = Path(__file__).resolve().parents[3]
SOLVER_GLOBS = (
    "src/rek/**/*.py",
    "custodian/*.py",
    "protocols/v1/**/*",
    "locks/*",
    "pyproject.toml",
)


def tree_digest(root: Path = PROJECT, globs: tuple[str, ...] = SOLVER_GLOBS) -> dict:
    files = {}
    for g in globs:
        for p in sorted(root.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                files[p.relative_to(root).as_posix()] = sha256_hex(p.read_bytes())
    digest = framed_digest("rek.solver_tree", [canonical_json(files)])
    return {"files": files, "digest": digest}


def write_solver_commitment(run: Path, extra: dict) -> dict:
    tree = tree_digest()
    rec = {"schema": "rek.solver_commitment/1", "solver_tree": tree["digest"], "files": tree["files"], **extra}
    rec["digest"] = record_digest("rek.solver_commitment", rec)
    atomic_write_json(run / "commitments" / "solver.json", rec)
    return rec


def verify_solver_commitment(run: Path) -> dict:
    rec = read_json(run / "commitments" / "solver.json")
    if record_digest("rek.solver_commitment", rec) != rec.get("digest"):
        return {"ok": False, "reason": "solver commitment record altered"}
    now = tree_digest()
    changed = sorted(k for k in set(rec["files"]) | set(now["files"]) if rec["files"].get(k) != now["files"].get(k))
    return {"ok": not changed, "changed": changed, "committed": rec["solver_tree"], "current": now["digest"]}


def build_seal(run: Path, task_commitment: str, solver_hash: str, artifacts: dict) -> dict:
    preds = {}
    for p in sorted((run / "decisions").glob("*.json")):
        preds[p.stem] = sha256_hex(p.read_bytes())
    for tid, art in artifacts.items():
        for kind, digest in art.items():
            if digest is None:
                continue
            files = list((run / "artifacts" / digest).glob("*"))
            if len(files) != 1 or sha256_hex(files[0].read_bytes()) != digest:
                raise IntegrityError(f"artifact {kind} for {tid} missing or changed")
    seal = {
        "schema": "rek.seal/1",
        "task_commitment": task_commitment,
        "predictions": preds,
        "artifacts": artifacts,
        "solver_hash": solver_hash,
    }
    seal["digest"] = record_digest("rek.seal", seal)
    return seal


def verify_seal(run: Path) -> dict:
    path = run / "commitments" / "seal.json"
    if not path.exists():
        return {"ok": False, "reason": "seal missing", "problems": ["seal missing"]}
    seal = read_json(path)
    problems = []
    if record_digest("rek.seal", seal) != seal.get("digest"):
        problems.append("seal digest mismatch")
    on_disk = {p.stem: sha256_hex(p.read_bytes()) for p in sorted((run / "decisions").glob("*.json"))}
    if on_disk != seal.get("predictions"):
        problems.append("decision files differ from seal")
    for tid, art in seal.get("artifacts", {}).items():
        for kind, digest in art.items():
            if digest is None:
                continue
            files = list((run / "artifacts" / digest).glob("*"))
            if len(files) != 1 or sha256_hex(files[0].read_bytes()) != digest:
                problems.append(f"artifact {kind} of {tid} changed or missing")
    return {"ok": not problems, "problems": problems, "digest": seal.get("digest")}


def artifact_path(run: Path, digest: str) -> Path:
    files = list((run / "artifacts" / digest).glob("*"))
    if len(files) != 1:
        raise IntegrityError(f"artifact {digest} missing")
    return files[0]

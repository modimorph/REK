"""Shared helpers for CPU-only end-to-end tests: unique run directories under runs/ and private/, CLI calls and step-level pipeline runs."""
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PY = sys.executable
TRUE_EPS = 3.7e-6


def new_run_id() -> str:
    return f"pytest-{uuid.uuid4().hex[:12]}"


def run_path(rid: str) -> Path:
    return ROOT / "runs" / rid


def private_path(rid: str) -> Path:
    return ROOT / "private" / rid


def cleanup(rid: str) -> None:
    shutil.rmtree(run_path(rid), ignore_errors=True)
    shutil.rmtree(private_path(rid), ignore_errors=True)


def rek(*args: str, timeout: int = 300):
    p = subprocess.run([PY, "-m", "rek", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        out = {}
    return p.returncode, out


def read(path: Path):
    return json.loads(Path(path).read_text())


def events(run: Path) -> list:
    return [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]


def staged_run(rid: str, cases: list, upto: str = "seal", seed: int = 1):
    from rek.evaluation import pipeline as P

    run = run_path(rid)
    P.freeze(run, mode="development", cases=cases, seed=seed, device="cpu")
    if upto == "freeze":
        return run
    P.discover(run)
    if upto == "discover":
        return run
    P.seal(run)
    if upto == "seal":
        return run
    P.evaluate(run, device="cpu")
    if upto == "evaluated":
        return run
    P.report(run)
    return run


def sealed_artifact(run: Path, kind: str = "cpu") -> Path:
    seal = read(run / "commitments" / "seal.json")
    digests = [a[kind] for a in seal["artifacts"].values() if a.get(kind)]
    files = list((run / "artifacts" / digests[0]).glob("*"))
    assert len(files) == 1
    return files[0]

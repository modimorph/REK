"""Read-only custodian helper: re-judges named CPU cases of one sealed target in a fresh process and prints their failure classes, without touching the ledger or the run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from custodian import judge  # noqa: E402
from rek.contracts import loads_strict, sha256_hex  # noqa: E402


def rejudge(private: Path, run: Path, target: str, case_ids: list[str]) -> dict:
    seal = loads_strict((run / "commitments" / "seal.json").read_bytes())
    digest = seal["artifacts"][target]["cpu"]
    files = list((run / "artifacts" / digest).glob("*"))
    if len(files) != 1 or sha256_hex(files[0].read_bytes()) != digest:
        return {"ok": False, "error": "sealed artifact missing or changed"}
    results = judge.judge_cpu(private, target, files[0], case_ids=case_ids)
    rows = [{"case_id": r["case_id"], "pass": bool(r.get("pass")), "failure_class": r.get("failure_class"), "reason": r.get("reason")} for r in results]
    return {"ok": True, "target": target, "results": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="failure_replay")
    ap.add_argument("--private", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--cases", required=True)
    a = ap.parse_args(argv)
    try:
        out = rejudge(Path(a.private), Path(a.run), a.target, [c for c in a.cases.split(",") if c])
    except Exception as e:
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out, sort_keys=True))
    return 0 if out.get("ok") else 4


if __name__ == "__main__":
    sys.exit(main())

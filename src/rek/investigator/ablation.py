"""Ablation helper (SPEC 10): run the fixed, active and coarse-grid policies on public development cases with one seed and summarize successes, query counts and time."""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

from rek.contracts import NORM_FAMILIES

from .search import POLICIES, solve, solver_hash

EPS_REL_TOL = 0.01


def judge_dev(case: dict, pred: dict) -> bool:
    if case["kind"] != "family":
        return pred["status"] != "identified"
    ir = pred["ir_or_null"]
    if pred["status"] != "identified" or ir is None or ir["family"] != case["family"]:
        return False
    if case["family"] in NORM_FAMILIES:
        return abs(ir["parameters"]["epsilon"] / case["epsilon"] - 1.0) <= EPS_REL_TOL
    return True


def run_ablation(oracle_factory=None, seed: int = 0, policies=POLICIES) -> dict:
    if oracle_factory is None:
        root = Path(__file__).resolve().parents[3]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from fixtures.dev.fixture_oracle import FixtureOracle
        oracle_factory = lambda: FixtureOracle(seed=seed)
    out = {"seed": seed, "solver_hash": solver_hash(), "policies": {}}
    for pol in policies:
        oracle = oracle_factory()
        rows = []
        t0 = time.monotonic()
        for tid in oracle.list_targets():
            case = oracle.case_of(tid)
            pred = solve(oracle, tid, pol, seed)
            rows.append({"case": case["case"], "status": pred["status"], "success": judge_dev(case, pred),
                         "queries": pred["budget_used"]["queries"], "false_accept": case["kind"] != "family"
                         and pred["status"] == "identified"})
        q = [r["queries"] for r in rows]
        out["policies"][pol] = {
            "successes": sum(r["success"] for r in rows),
            "total": len(rows),
            "false_accepts": sum(r["false_accept"] for r in rows),
            "median_queries": statistics.median(q),
            "max_queries": max(q),
            "seconds": round(time.monotonic() - t0, 3),
            "rows": rows,
        }
    return out


def table(result: dict) -> str:
    lines = ["policy  successes  false_accepts  median_q  max_q  seconds"]
    for pol, r in result["policies"].items():
        lines.append(f"{pol:<7} {r['successes']:>3}/{r['total']:<5} {r['false_accepts']:>13} {r['median_queries']:>9} "
                     f"{r['max_queries']:>6} {r['seconds']:>8}")
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_ablation(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(f"seed={res['seed']} solver_hash={res['solver_hash'][:16]}")
    print(table(res))

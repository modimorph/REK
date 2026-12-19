"""Thin REK CLI: every command prints one final JSON object to stdout, progress to stderr, and exits with the SPEC 6.1 codes."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from rek import contracts as C

PROJECT = Path(__file__).resolve().parents[2]

GROUP_SELECTION = {
    "contract": ["tests/oracle"],
    "isolation": ["tests/custodian", "tests/oracle", "-k", "isolation or import or reorder or permut or leak"],
    "budget": ["tests/oracle", "tests/custodian", "-k", "budget or cap or idempot or restart or integrity"],
    "ir": ["tests/ir"],
    "numerical": ["tests/custodian", "tests/investigator", "-k", "reference or analytic or softmax or sigmoid or gelu or zero or numeric or boundary or median"],
    "science": ["tests/investigator"],
    "emitter": ["tests/emitter"],
    "device": ["tests/backend", "-m", "device"],
    "timing": ["tests/timing"],
    "integrity": ["tests/integrity", "tests/e2e"],
    "resilience": ["tests/resilience"],
    "reporting": ["tests/reporting"],
}


def resolve_run(p: str) -> Path:
    path = (PROJECT / p).resolve() if not os.path.isabs(p) else Path(p).resolve()
    runs = (PROJECT / "runs").resolve()
    if runs not in path.parents:
        raise C.ContractError("run directory must be beneath runs/")
    return path


def replay_exit_code(r: dict) -> int:
    if r["verdict"] == "INTEGRITY_FAILED":
        return C.EXIT_INTEGRITY
    if r["verdict"] == "PARTIAL_MANIFEST_NOT_BUILT":
        print("rek replay: PARTIAL, manifest not built yet; run report, then replay again for a complete verification", file=sys.stderr)
    return 0 if r["ok"] else C.EXIT_VERIFY_FAILED


def emit(obj: dict, code: int = 0) -> int:
    print(json.dumps(obj, sort_keys=True, default=str))
    return code


def run_checks(run: Path, groups: list[str], gpu: bool) -> dict:
    from rek.evidence.store import atomic_write_json, read_json

    out_dir = run / "checks" / "pytest"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = run / "checks" / "tests.json"
    results = read_json(path) if path.exists() else {}
    for g in groups:
        sel = GROUP_SELECTION[g]
        if g == "device" and not gpu:
            results[g] = {"exit_code": None, "skipped_reason": "device tests need --gpu", "passed": 0}
            continue
        xml = out_dir / f"{g}.xml"
        env = dict(os.environ)
        if g == "device":
            env["REK_GPU"] = "1"
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *sel]
        t0 = time.monotonic()
        p = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, env=env, timeout=3600)
        rec = {"exit_code": p.returncode, "command": "python -m pytest -q " + " ".join(sel), "seconds": round(time.monotonic() - t0, 2), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        rec.update(parse_junit(xml))
        (out_dir / f"{g}.log").write_text(p.stdout[-20000:] + p.stderr[-5000:], encoding="utf-8")
        results[g] = rec
        print(f"[checks] {g}: exit {p.returncode} passed {rec.get('passed')} failed {rec.get('failed')}", file=sys.stderr)
    atomic_write_json(path, results)
    return results


def parse_junit(xml: Path) -> dict:
    if not xml.exists():
        return {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    root = ET.parse(xml).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    tot = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for s in suites:
        for k in tot:
            tot[k] += int(s.get(k, 0))
    return {"passed": tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"], "failed": tot["failures"], "errors": tot["errors"], "skipped": tot["skipped"]}


def load_dev_cases(case: str | None, suite: str | None) -> list:
    from rek.evidence.store import read_json

    data = read_json(PROJECT / "fixtures" / "dev" / "cases.json")
    cases = [c for c in (data["cases"] if isinstance(data, dict) else data) if to_custodian_case(c) is not None]
    if case:
        named = [c for c in cases if c.get("case") == case]
        matched = named or [c for c in cases if case in (c.get("family"), c.get("control"))]
        if not matched:
            raise C.ContractError(f"unknown dev case {case}")
        cases = matched[:1]
    return [to_custodian_case(c) for c in cases]


CUSTODIAN_CONTROLS = {"reverse": (), "affine": ("slope", "offset"), "square": (), "gain_norm": ("gain", "epsilon")}


def to_custodian_case(c: dict) -> dict | None:
    if c.get("kind") == "family":
        out = {"family": c["family"]}
        if "epsilon" in c:
            out["params"] = {"epsilon": float(c["epsilon"])}
        return out
    if c.get("kind") == "control" and c.get("control") in CUSTODIAN_CONTROLS:
        keys = CUSTODIAN_CONTROLS[c["control"]]
        out = {"control": c["control"]}
        if keys:
            out["params"] = {k: float(c[k]) for k in keys}
        return out
    return None


def summarize_dev_run(run: Path) -> dict:
    import statistics
    from rek.evidence.store import read_json

    targets = read_json(run / "results" / "targets.json")
    decisions = [read_json(p) for p in sorted((run / "decisions").glob("*.json"))]
    q = [d["budget_used"]["queries"] for d in decisions if d.get("budget_used")]
    pol = decisions[0].get("policy") or read_json(run / "run.json").get("policy") or run.name
    ok = sum(1 for v in targets.values() if v["outcome"] in ("recovered", "abstained_correct"))
    return {run.name: {
        "successes": ok,
        "cases": len(targets),
        "recovered": sum(1 for v in targets.values() if v["outcome"] == "recovered"),
        "rejected_controls": sum(1 for v in targets.values() if v["outcome"] == "abstained_correct"),
        "false_accepts": sum(1 for v in targets.values() if v["outcome"] == "false_accept"),
        "median_queries": statistics.median(q) if q else None,
        "max_queries": max(q) if q else None,
        "total_queries": sum(q),
        "seconds": round(sum((d.get("wall_seconds") or 0) for d in decisions), 3),
        "run_id": run.name,
    }}


def v2_solve(a) -> int:
    import shlex

    from rek.v2.proto import ProtoError
    from rek.v2.solve import solve_all

    try:
        summary = solve_all(shlex.split(a.worker_cmd), Path(a.out), [t for t in a.targets.split(",") if t] or None, cwd=a.worker_cwd)
    except (ProtoError, OSError) as e:
        return emit({"ok": False, "error": "oracle", "detail": str(e)[:200]}, C.EXIT_BACKEND_UNAVAILABLE)
    summary.pop("per_target", None)
    return emit({"ok": True, **summary, "out": str(a.out)})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rek", description="REK v1: reverse engineer row-wise kernels from behavior")
    ap.add_argument("--json", action="store_true", help="JSON output (always on)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("doctor")
    p.add_argument("--device", default="auto")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("dev")
    p.add_argument("--case")
    p.add_argument("--suite")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=81)
    p.add_argument("--policy", default="active")
    p.add_argument("--run", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("attn-solve")
    p.add_argument("--worker-cmd", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cwd")
    p.add_argument("--only", default="")
    p = sub.add_parser("freeze")
    p.add_argument("--protocol", default="protocols/v1")
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--json", action="store_true")
    for name in ("discover", "seal", "evaluate", "bench", "report", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--json", action="store_true")
        if name == "evaluate":
            p.add_argument("--device", default="auto")
        if name == "report":
            p.add_argument("--suffix", default=None)
            p.add_argument("--rebuild", action="store_true")
        if name == "replay":
            p.add_argument("--verify", action="store_true")
            p.add_argument("--strict", action="store_true")
        if name == "discover":
            p.add_argument("--policy", default="active")
            p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("audit")
    p.add_argument("--run", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("replay-failure")
    p.add_argument("--run", required=True)
    p.add_argument("--target")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("checks")
    p.add_argument("--run", required=True)
    p.add_argument("--groups", default=",".join(GROUP_SELECTION))
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("ablate")
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--dev-runs", default="")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("v2-solve")
    p.add_argument("--worker-cmd", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--targets", default="")
    p.add_argument("--worker-cwd", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "v2-solve":
        return v2_solve(a)
    if a.cmd == "attn-solve":
        from rek.attn.wire import solve_all

        summary = solve_all(a.worker_cmd, Path(a.out), a.cwd, [t for t in a.only.split(",") if t])
        identified = sum(1 for r in summary if r["status"] == "identified")
        return emit({"ok": True, "count": len(summary), "identified": identified, "abstained": len(summary) - identified,
                     "queries": sum(r["queries_used"] for r in summary), "targets": summary})

    from rek.evaluation import pipeline as P
    from rek.evidence.store import atomic_write_json

    try:
        if a.cmd == "doctor":
            d = P.doctor(a.device)
            code = 0 if d["ok"] else C.EXIT_VERIFY_FAILED
            if a.device in ("gpu", "cuda") and d["gpu"].get("status") not in ("validated", "executed"):
                code = C.EXIT_BACKEND_UNAVAILABLE
            return emit(d, code)
        if a.cmd == "dev":
            run = resolve_run(a.run)
            cases = load_dev_cases(a.case, a.suite)
            steps = {"freeze": P.freeze(run, mode="development", cases=cases, seed=a.seed, device=a.device)}
            steps["discover"] = P.discover(run, policy=a.policy, seed=0)
            steps["seal"] = P.seal(run)
            steps["evaluate"] = P.evaluate(run, device=a.device)
            if a.device != "cpu":
                steps["bench"] = P.bench(run)
            steps["report"] = P.report(run)
            return emit({"ok": True, "run": P.rel(run), "steps": steps})
        if a.cmd == "freeze":
            return emit(P.freeze(resolve_run(a.run), mode="final", device=a.device))
        if a.cmd == "discover":
            r = P.discover(resolve_run(a.run), policy=a.policy, seed=a.seed)
            return emit(r, 0 if r["ok"] else C.EXIT_BUDGET)
        if a.cmd == "seal":
            r = P.seal(resolve_run(a.run))
            if r["ok"]:
                return emit(r, 0)
            if "failure_class" in r:
                return emit(r, C.EXIT_INTEGRITY if r["failure_class"] == "integrity_error" else C.EXIT_VERIFY_FAILED)
            return emit(r, C.EXIT_INTEGRITY)
        if a.cmd == "evaluate":
            r = P.evaluate(resolve_run(a.run), device=a.device)
            code = 0 if r["ok"] else (C.EXIT_INTEGRITY if "integrity" in r else C.EXIT_VERIFY_FAILED)
            return emit(r, code)
        if a.cmd == "bench":
            r = P.bench(resolve_run(a.run))
            return emit(r, 0 if r.get("ok") else C.EXIT_BACKEND_UNAVAILABLE)
        if a.cmd == "report":
            if a.suffix:
                from rek.evidence.report import write_suffixed
                run = resolve_run(a.run)
                from rek.evidence import integrity as I
                vb = I.verify_bundle(run)
                if not vb["ok"]:
                    raise C.IntegrityError("report refused, bundle fails verification: " + "; ".join(f"{f['code']}: {f['detail']}" for f in vb["failures"]))
                P.verify_results(run)
                return emit(write_suffixed(run, a.suffix))
            return emit(P.report(resolve_run(a.run), rebuild=a.rebuild))
        if a.cmd == "replay":
            run = resolve_run(a.run)
            r = P.replay(run, strict=a.strict)
            r["saved_to"] = P.rel(P.save_replay(run, r))
            return emit(r, replay_exit_code(r))
        if a.cmd == "audit":
            from rek.evidence import integrity as I
            run = resolve_run(a.run)
            vb = I.verify_bundle(run)
            audit = vb["manifest"]
            fails = vb["failures"]
            out = {"ok": not fails and audit["status"] == "verified", "run": P.rel(run), "manifest_status": audit["status"], "anchor_status": vb["anchors"]["status"], "missing": audit["missing"], "modified": audit["modified"], "extra": audit["extra"], "renamed": audit["renamed"], "failures": fails}
            if fails:
                return emit(out, C.EXIT_INTEGRITY)
            return emit(out, 0 if out["ok"] else C.EXIT_VERIFY_FAILED)
        if a.cmd == "replay-failure":
            from rek.evidence.failure_replay import replay_failures
            run = resolve_run(a.run)
            r = replay_failures(run, PROJECT, P.private_dir_for(run), target=a.target)
            if r["ok"]:
                return emit(r, 0)
            only_private = r["needs_private"] > 0 and all(c["status"] in ("reproduced", "needs_private") for c in r["cases"]) and all(x["verdict"] == "reproduced" or x["verdict"].startswith("not_replayable:") for x in r["failed_steps"])
            return emit(r, C.EXIT_NEEDS_PRIVATE if only_private else C.EXIT_VERIFY_FAILED)
        if a.cmd == "checks":
            run = resolve_run(a.run)
            groups = [g for g in a.groups.split(",") if g]
            r = run_checks(run, groups, a.gpu)
            ok = all(v.get("exit_code") in (0, None) for v in r.values())
            return emit({"ok": ok, "groups": {k: {kk: v.get(kk) for kk in ("exit_code", "passed", "failed", "skipped")} for k, v in r.items()}}, 0 if ok else C.EXIT_VERIFY_FAILED)
        if a.cmd == "ablate":
            from rek.investigator.ablation import run_ablation
            run = resolve_run(a.run)
            r = run_ablation(seed=a.seed)
            r["source_fixture"] = "fixtures/dev/fixture_oracle.py (in-process public dev oracle)"
            if a.dev_runs:
                r["real_oracle"] = {"source": "custodian oracle worker on public dev challenges", "policies": {}}
                for d in a.dev_runs.split(","):
                    r["real_oracle"]["policies"].update(summarize_dev_run(resolve_run(d)))
            run.mkdir(parents=True, exist_ok=True)
            atomic_write_json(run / "checks" / "ablation.json", r)
            return emit({"ok": True, "ablation": r})
    except C.ContractError as e:
        return emit({"ok": False, "error": "contract", "detail": str(e)}, C.EXIT_CONTRACT)
    except C.BudgetError as e:
        return emit({"ok": False, "error": "budget", "detail": str(e)}, C.EXIT_BUDGET)
    except C.IntegrityError as e:
        return emit({"ok": False, "error": "integrity", "detail": str(e)}, C.EXIT_INTEGRITY)
    return 2


if __name__ == "__main__":
    sys.exit(main())

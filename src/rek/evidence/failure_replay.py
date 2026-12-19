"""Re-execution of recorded failures: each failed CPU case is re-run from the sealed artifact and its failure class compared with the stored record."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rek.contracts import IntegrityError, loads_strict
from rek.evidence import integrity as I

FAILED_STEP_STATUSES = ("failed", "refused", "transient_failure", "error")


def recorded_cpu_failures(run: Path) -> list[dict]:
    out = []
    for path in sorted((Path(run) / "results" / "cases_cpu").glob("*.jsonl")):
        for n, line in enumerate(path.read_bytes().split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                rec = loads_strict(line)
            except Exception:
                raise IntegrityError(f"CASES_UNREADABLE: {path.name} line {n}")
            if rec.get("pass") is False:
                out.append({"target": rec["target"], "case_id": rec["case_id"], "failure_class": rec.get("failure_class"), "reason": rec.get("reason")})
    return out


NOT_REPLAYABLE_EVENTS = {
    "gpu_job_attempt": "requires_gpu_and_remote_host",
    "gpu_job_end": "requires_gpu_and_remote_host",
    "judge_gpu": "requires_gpu_and_remote_host",
    "judge_cpu": "custodian_ledger_is_single_use",
    "score": "custodian_ledger_is_single_use",
    "verify_commitments": "custodian_ledger_is_single_use",
    "evaluation_start": "custodian_ledger_is_single_use",
    "seal_receipt": "custodian_receipt_is_write_once",
    "solver_commitment_check": "depends_on_working_tree_at_failure_time",
    "doctor": "depends_on_host_environment_at_failure_time",
}
NOT_REPLAYABLE_DECISIONS = {
    "internal_error": "solver_run_depends_on_live_oracle_worker_and_private_data",
    "invalid_response": "solver_run_depends_on_live_oracle_worker_and_private_data",
    "timeout": "wall_clock_budget_dependent",
}


def recorded_failed_steps(run: Path) -> list[dict]:
    steps = []
    for e in read_events(run):
        if e.get("status") in FAILED_STEP_STATUSES:
            step = {"seq": e["seq"], "event_type": e["event_type"], "subject": e.get("subject"), "status": e["status"], "extra": e.get("extra") or {}, "evidence_ids": e.get("evidence_ids") or []}
            steps.append(step)
    for p in sorted((Path(run) / "decisions").glob("*.json")):
        d = loads_strict(p.read_bytes())
        if d.get("status") in NOT_REPLAYABLE_DECISIONS:
            steps.append({"decision": p.stem, "event_type": "decision", "status": d["status"], "stop_reason": d.get("stop_reason"), "extra": {}, "evidence_ids": []})
    return steps


def replay_seal_failure(run: Path, step: dict) -> dict:
    from rek.backends.cpu import CpuBackendError, run_cpu_module
    from rek.contracts import sha256_hex
    from rek.evaluation.pipeline import replay_inputs

    digest = (step.get("evidence_ids") or [None])[0]
    files = list((Path(run) / "artifacts" / str(digest)).glob("*")) if digest else []
    if len(files) != 1 or sha256_hex(files[0].read_bytes()) != digest:
        raise IntegrityError(f"ARTIFACT_MODIFIED: sealed-time artifact {digest} missing or changed")
    recorded = step["extra"].get("failure_class")
    try:
        run_cpu_module(str(files[0]), replay_inputs())
    except CpuBackendError as e:
        replayed = e.kind
    else:
        replayed = None
    verdict = "not_reproduced" if replayed is None else ("reproduced" if replayed == recorded else "class_changed")
    return {"verdict": verdict, "recorded_class": recorded, "replayed_class": replayed}


def step_verdict(run: Path, step: dict) -> dict:
    out = {k: step[k] for k in ("seq", "event_type", "subject", "status", "decision", "stop_reason") if k in step}
    et = step["event_type"]
    if et == "seal_failed":
        return {**out, **replay_seal_failure(run, step)}
    if et == "decision":
        return {**out, "verdict": "not_replayable:" + NOT_REPLAYABLE_DECISIONS[step["status"]]}
    if et in NOT_REPLAYABLE_EVENTS:
        return {**out, "verdict": "not_replayable:" + NOT_REPLAYABLE_EVENTS[et]}
    return {**out, "verdict": "not_replayable:no_replay_procedure_for_event_type"}


def read_events(run: Path) -> list[dict]:
    chain = I.check_chain(run)
    if not chain["ok"]:
        raise IntegrityError(f"{chain['failures'][0]['code']}: {chain['failures'][0]['detail']}")
    return [loads_strict(line) for line in (Path(run) / "events.jsonl").read_bytes().split(b"\n") if line.strip()]


def rejudge(project: Path, private: Path, run: Path, target: str, cases: list[str]) -> dict:
    cmd = [sys.executable, "-I", str(Path(project) / "custodian" / "failure_replay.py"), "--private", str(private), "--run", str(run), "--target", target, "--cases", ",".join(cases)]
    p = subprocess.run(cmd, cwd=project, capture_output=True, text=True, timeout=3600)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": "helper printed no JSON", "stderr_tail": p.stderr[-300:]}


def replay_failures(run: Path, project: Path, private: Path, target: str | None = None) -> dict:
    run = Path(run)
    vb = I.verify_bundle(run, private, allow_seal_refused=True)
    if not vb["ok"]:
        raise IntegrityError("failure replay refused, bundle verification failed: " + "; ".join(f"{f['code']}: {f['detail']}" for f in vb["failures"]))
    seal_refused_run = bool(vb["seal"].get("refused"))
    failures = [] if seal_refused_run else recorded_cpu_failures(run)
    if target:
        failures = [f for f in failures if f["target"] == target]
    by_target: dict[str, list[dict]] = {}
    for f in failures:
        by_target.setdefault(f["target"], []).append(f)
    cases = []
    have_private = Path(private).is_dir()
    for tid, recs in sorted(by_target.items()):
        if not have_private:
            cases += [{**r, "status": "needs_private", "reason_detail": "private directory not available, expected outputs cannot be regenerated"} for r in recs]
            continue
        res = rejudge(project, private, run, tid, [r["case_id"] for r in recs])
        if not res.get("ok"):
            cases += [{**r, "status": "replay_error", "reason_detail": res.get("error")} for r in recs]
            continue
        again = {r["case_id"]: r for r in res["results"]}
        for r in recs:
            got = again.get(r["case_id"])
            if got is None:
                cases.append({**r, "status": "not_reproduced", "replayed_class": None})
            elif got["pass"]:
                cases.append({**r, "status": "not_reproduced", "replayed_class": None, "reason_detail": "case passes on re-execution"})
            elif got["failure_class"] == r["failure_class"]:
                cases.append({**r, "status": "reproduced", "replayed_class": got["failure_class"]})
            else:
                cases.append({**r, "status": "class_changed", "replayed_class": got["failure_class"]})
    steps = [] if target else [step_verdict(run, x) for x in recorded_failed_steps(run)]
    replayable = [x for x in steps if not x["verdict"].startswith("not_replayable:")]
    ok = all(c["status"] == "reproduced" for c in cases) and all(x["verdict"] == "reproduced" for x in replayable)
    if failures:
        status = "all_reproduced" if ok else "not_all_reproduced"
    elif replayable:
        status = "steps_reproduced" if ok else "not_all_reproduced"
    else:
        status = "no_cpu_case_failures_recorded"
    return {
        "ok": ok,
        "status": status,
        "manifest_status": vb["manifest_status"],
        "anchor_status": vb["anchors"]["status"],
        "needs_private": sum(1 for c in cases if c["status"] == "needs_private"),
        "recorded_case_failures": len(failures),
        "reproduced": sum(1 for c in cases if c["status"] == "reproduced"),
        "cases": cases,
        "failed_steps": steps,
        "steps_reproduced": sum(1 for x in replayable if x["verdict"] == "reproduced"),
        "steps_not_replayable": sum(1 for x in steps if x["verdict"].startswith("not_replayable:")),
        "note": "failed CPU cases and pure CPU deterministic failed steps are re-executed; other failed steps carry an explicit not_replayable:<reason> verdict",
    }

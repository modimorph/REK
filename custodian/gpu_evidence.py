"""Checks that a target's GPU evidence is bound to the sealed GPU artifact and to a successful, chained gpu_job_end event of this run."""
from __future__ import annotations

from pathlib import Path

from rek.contracts import loads_strict
from rek.evidence.store import RunStore


def _family(run: Path, tid: str):
    path = run / "decisions" / f"{tid}.json"
    if not path.exists():
        return None
    pred = loads_strict(path.read_bytes())
    ir = pred.get("ir_or_null") if isinstance(pred, dict) else None
    return ir.get("family") if isinstance(ir, dict) else None


def _matching_end(events: list, tid: str, job_id, pid):
    for e in events:
        extra = e.get("extra") or {}
        if (
            e.get("event_type") == "gpu_job_end"
            and e.get("status") == "ok"
            and extra.get("job_id") == job_id
            and str(extra.get("remote_pid")) == str(pid)
            and tid in str(e.get("subject", "")).split(",")
        ):
            return e
    return None


def gpu_evidence_problems(run: Path, tid: str, gpu_digest: str, ev: dict) -> list[str]:
    problems = []
    if not isinstance(ev, dict) or not ev:
        return ["no_evidence"]
    if ev.get("bundle_sha256") != gpu_digest:
        problems.append("bundle_sha256_mismatch")
    family = _family(run, tid)
    kernel = ev.get("kernel_name")
    if not family or kernel != f"rek_{family}_kernel":
        problems.append("kernel_name_mismatch")
    profiled = ev.get("profiler_cuda_kernels")
    if not isinstance(profiled, list) or kernel not in profiled:
        problems.append("kernel_not_profiled")
    ident = ev.get("job_identity")
    job_id = ident.get("job_id") if isinstance(ident, dict) else None
    pid = ident.get("remote_pid") if isinstance(ident, dict) else None
    store = RunStore(run)
    chain = store.verify_chain()
    if not chain["ok"]:
        problems.append("event_chain_invalid")
    elif not job_id or pid in (None, "") or _matching_end(store.events(), tid, job_id, pid) is None:
        problems.append("no_matching_gpu_job_end")
    return problems

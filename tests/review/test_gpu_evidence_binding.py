"""Planted GPU outputs with a bare evidence record must not pass; realistic evidence bound to the seal and a chained gpu_job_end must pass."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodian import cli, gpu_evidence
from rek.evidence.store import RunStore

TID = "aaaa000000000001"
DIGEST = "d" * 64
JOB = "run-val-1"
PID = "4242"


def realistic(**over):
    ev = {
        "bundle_sha256": DIGEST,
        "custom_dispatch": True,
        "device": {"name": "NVIDIA GeForce RTX 4090"},
        "kernel_name": "rek_rms_kernel",
        "profiler_cuda_kernels": ["rek_rms_kernel", "void at::native::FillFunctor"],
        "job_identity": {"job_id": JOB, "remote_pid": PID},
    }
    ev.update(over)
    return ev


def make_run(tmp_path, with_event=True, status="ok"):
    run = tmp_path / "run"
    (run / "decisions").mkdir(parents=True)
    (run / "decisions" / f"{TID}.json").write_text(json.dumps({"ir_or_null": {"family": "rms"}}))
    st = RunStore(run)
    if with_event:
        st.event("gpu_job_start", subject=TID, job_id=JOB)
        st.event("gpu_job_end", subject=f"{TID},bbbb", status=status, job_id=JOB, remote_pid=PID)
    return run


def test_planted_evidence_without_events_fails(tmp_path):
    run = make_run(tmp_path, with_event=False)
    planted = {"custom_dispatch": True, "device": {"name": "NVIDIA GeForce RTX 4090"}}
    problems = gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, planted)
    assert "bundle_sha256_mismatch" in problems and "no_matching_gpu_job_end" in problems


def test_realistic_evidence_passes(tmp_path):
    run = make_run(tmp_path)
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic()) == []


def test_each_binding_is_required(tmp_path):
    run = make_run(tmp_path)
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic(bundle_sha256="e" * 64))
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic(kernel_name="rek_gelu_tanh_kernel"))
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic(profiler_cuda_kernels=["other"]))
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic(job_identity={"job_id": JOB, "remote_pid": "1"}))
    assert gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic(job_identity={"job_id": "x", "remote_pid": PID}))
    assert gpu_evidence.gpu_evidence_problems(run, "cccc000000000002", DIGEST, realistic())


def test_failed_end_event_does_not_count(tmp_path):
    run = make_run(tmp_path, status="error")
    assert "no_matching_gpu_job_end" in gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic())


def test_broken_chain_fails(tmp_path):
    run = make_run(tmp_path)
    path = run / "events.jsonl"
    lines = path.read_text().splitlines()
    rec = json.loads(lines[-1])
    rec["subject"] = f"{TID},zzzz"
    lines[-1] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    assert "event_chain_invalid" in gpu_evidence.gpu_evidence_problems(run, TID, DIGEST, realistic())


def run_judge(monkeypatch, run, ev):
    (run / "commitments").mkdir(exist_ok=True)
    (run / "checks" / "gpu_outputs").mkdir(parents=True, exist_ok=True)
    (run / "checks" / "gpu_evidence").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run / "checks" / "gpu_outputs" / f"{TID}.npz", c0=np.zeros(2))
    (run / "checks" / "gpu_evidence" / f"{TID}.json").write_text(json.dumps(ev))
    stored = {}
    results = [{"case_id": "c0", "path": "gpu", "pass": True, "max_norm_error": 0.0}] * 192
    monkeypatch.setattr(cli, "_sealed", lambda a: (run, {"artifacts": {TID: {"cpu": "c" * 64, "gpu": DIGEST}}}))
    monkeypatch.setattr(cli.judge, "judge_gpu_outputs", lambda *a: results)
    monkeypatch.setattr(cli.ledger, "store_result", lambda priv, impl, tid, dig, agg: stored.update(agg))
    monkeypatch.setattr(cli, "_publish", lambda *a: None)
    monkeypatch.setattr(cli, "_write_cases", lambda *a: None)
    out = cli.cmd_judge_gpu(Namespace(private="x", run=str(run)))
    return out, stored


def test_cmd_judge_gpu_rejects_planted_attack(tmp_path, monkeypatch):
    run = make_run(tmp_path, with_event=False)
    out, stored = run_judge(monkeypatch, run, {"custom_dispatch": True, "device": {"name": "NVIDIA GeForce RTX 4090"}})
    assert out["passed"] == 0
    assert stored["pass"] is False and "integrity_error" in stored["failure_classes"]


def test_cmd_judge_gpu_accepts_realistic_evidence(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    out, stored = run_judge(monkeypatch, run, realistic())
    assert out["passed"] == 1 and stored["pass"] is True

"""End-to-end CPU runs: positive, control, broken modules, tamper, no-reopen, replay and reporting checks against the real CLI and custodian."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import e2e_helpers as H
from rek import contracts as C
from rek.emit.cpu import render_cpu


def dev_run(rid, case):
    return H.rek("dev", "--case", case, "--device", "cpu", "--seed", "81", "--run", f"runs/{rid}")


def only_target(run):
    targets = H.read(run / "results" / "targets.json")
    assert len(targets) == 1
    return next(iter(targets.values()))


def test_dev_rms_recovered(rid):
    code, out = dev_run(rid, "rms")
    run = H.run_path(rid)
    assert code == 0 and out["ok"]
    t = only_target(run)
    assert t["outcome"] == "recovered" and t["true_family"] == "rms" and t["cpu_pass"] is True
    tid = next(iter(H.read(run / "results" / "targets.json")))
    agg = H.read(run / "checks" / "cpu_results" / f"{tid}.json")
    assert agg["cases"] == 192 and agg["passed"] == 192 and agg["pass"] is True
    assert (run / "REPORT.md").stat().st_size > 0
    assert (run / "manifest.json").exists() and (run / "summary.json").exists()
    assert H.read(run / "run.json")["state"] == "REPORTED"


def test_dev_reverse_control_abstained_correct(rid):
    code, _ = dev_run(rid, "reverse")
    assert code == 0
    assert only_target(H.run_path(rid))["outcome"] == "abstained_correct"


def judge_module(rid, source):
    from custodian import judge

    run = H.staged_run(rid, [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}], upto="freeze")
    tid = H.read(run / "challenge.json")["ids"][0]
    d = Path(tempfile.mkdtemp())
    try:
        p = d / "kernel.py"
        p.write_bytes(source)
        results = judge.judge_cpu(H.private_path(rid), tid, p)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return len(results), sum(1 for r in results if r["pass"])


def test_judge_accepts_true_epsilon_module(rid):
    n, ok = judge_module(rid, render_cpu(C.make_ir("rms", H.TRUE_EPS)))
    assert n == 192 and ok == 192


def test_judge_rejects_wrong_epsilon_module(rid):
    n, ok = judge_module(rid, render_cpu(C.make_ir("rms", 1.5 * H.TRUE_EPS)))
    assert n == 192 and ok < 192


def test_judge_rejects_wrong_output_coordinate(rid):
    base = render_cpu(C.make_ir("rms", H.TRUE_EPS))
    wrapper = base + b"\n_inner = run\n\ndef run(x):\n    y = _inner(x)\n    y = y.copy()\n    y[:, 0] = y[:, 0] + 0.5\n    return y\n"
    n, ok = judge_module(rid, wrapper)
    assert n == 192 and ok < 192


@pytest.fixture
def sealed(rid):
    run = H.staged_run(rid, [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}], upto="seal")
    return run


def test_tampered_decision_after_seal_is_invalid(sealed):
    dpath = next((sealed / "decisions").glob("*.json"))
    rec = json.loads(dpath.read_text())
    rec["stop_reason"] = "tampered"
    dpath.write_text(json.dumps(rec))
    code, out = H.rek("evaluate", "--run", f"runs/{sealed.name}", "--device", "cpu")
    assert code == 6
    assert H.read(sealed / "run.json")["state"] == "INVALID"


def test_changed_artifact_after_seal_is_invalid(sealed):
    art = H.sealed_artifact(sealed)
    art.write_bytes(art.read_bytes() + b"\n")
    code, _ = H.rek("evaluate", "--run", f"runs/{sealed.name}", "--device", "cpu")
    assert code == 6
    assert H.read(sealed / "run.json")["state"] == "INVALID"


def test_discover_after_seal_is_refused(sealed):
    code, out = H.rek("discover", "--run", f"runs/{sealed.name}")
    assert code == 6 and out["ok"] is False
    assert H.read(sealed / "run.json")["state"] == "SEALED"


def test_second_evaluate_on_reported_run_refused_and_judge_once(rid):
    code, _ = dev_run(rid, "rms")
    assert code == 0
    run = H.run_path(rid)
    before = sum(1 for e in H.events(run) if e["event_type"] == "judge_cpu")
    assert before == 1
    code, out = H.rek("evaluate", "--run", f"runs/{rid}", "--device", "cpu")
    assert code != 0 and out["ok"] is False
    assert sum(1 for e in H.events(run) if e["event_type"] == "judge_cpu") == 1
    assert H.read(run / "run.json")["state"] == "REPORTED"


def test_replay_verify_ok_then_fails_after_artifact_byte_change(rid):
    code, _ = dev_run(rid, "rms")
    assert code == 0
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 0 and out["ok"]
    assert any(r["status"] == "reproduced" for r in out["re_execution"])
    run = H.run_path(rid)
    art = H.sealed_artifact(run)
    data = bytearray(art.read_bytes())
    data[-1] ^= 0x01
    art.write_bytes(bytes(data))
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6 and out["ok"] is False and any(f["code"] == "ARTIFACT_MODIFIED" for f in out["integrity_failures"])


def test_report_counts_sum_to_targets(rid):
    cases = [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}, {"family": "softmax"}, {"control": "reverse"}]
    run = H.staged_run(rid, cases, upto="report")
    s = H.read(run / "summary.json")
    counts = s["research"]["outcome_counts"]
    assert sum(counts.values()) == len(cases) == len(s["targets"])


def test_precision_null_when_nothing_identified(rid):
    run = H.staged_run(rid, [{"control": "reverse"}], upto="report")
    s = H.read(run / "summary.json")
    assert all(t["decision"] != "identified" for t in s["targets"])
    assert s["research"]["precision"] is None

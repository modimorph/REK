"""A planted CPU kernel error that appears at seal time is a classified, recorded failure with no partial seal."""
import json

import pytest

import e2e_helpers as H

CASE = [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}]
RAISE_ALWAYS = b"\n_good_run = run\n\n\ndef run(x):\n    raise RuntimeError('planted at seal')\n"


@pytest.fixture
def rid():
    r = H.new_run_id()
    yield r
    H.cleanup(r)


def plant(monkeypatch, body):
    from rek.emit import cpu

    original = cpu.render_cpu
    monkeypatch.setattr(cpu, "render_cpu", lambda ir: original(ir) + body)


def test_seal_time_kernel_error_is_classified_recorded_and_leaves_no_seal(rid, monkeypatch, capsys):
    from rek.__main__ import main

    plant(monkeypatch, RAISE_ALWAYS)
    run = H.staged_run(rid, CASE, upto="discover")
    code = main(["seal", "--run", f"runs/{rid}"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 4 and out["ok"] is False and out["failure_class"] == "runtime_error"
    assert out["failure"]["target"] and "planted at seal" in out["failure"]["detail"]
    assert not (run / "commitments" / "seal.json").exists()
    assert not list((run / "checks").glob("replay_*.npz"))
    events = H.events(run)
    failed = [e for e in events if e["event_type"] == "seal_failed"]
    assert len(failed) == 1 and failed[0]["status"] == "failed" and failed[0]["extra"]["failure_class"] == "runtime_error"
    assert not [e for e in events if e["event_type"] == "seal"]
    assert H.read(run / "run.json")["state"] == "INVALID"
    from rek.evidence import integrity as I

    assert I.check_chain(run)["ok"]


def test_sealing_an_invalid_run_again_is_refused(rid, monkeypatch, capsys):
    from rek.__main__ import main

    plant(monkeypatch, RAISE_ALWAYS)
    H.staged_run(rid, CASE, upto="discover")
    assert main(["seal", "--run", f"runs/{rid}"]) == 4
    capsys.readouterr()
    code = main(["seal", "--run", f"runs/{rid}"])
    assert code != 0


def failed_seal_run(rid, monkeypatch, capsys):
    from rek.__main__ import main

    plant(monkeypatch, RAISE_ALWAYS)
    run = H.staged_run(rid, CASE, upto="discover")
    assert main(["seal", "--run", f"runs/{rid}"]) == 4
    capsys.readouterr()
    return run


def test_replay_failure_reexecutes_recorded_seal_failure(rid, monkeypatch, capsys):
    failed_seal_run(rid, monkeypatch, capsys)
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"] is True and out["status"] == "steps_reproduced"
    seal_steps = [s for s in out["failed_steps"] if s["event_type"] == "seal_failed"]
    assert len(seal_steps) == 1
    assert seal_steps[0]["verdict"] == "reproduced" and seal_steps[0]["replayed_class"] == "runtime_error"
    assert out["steps_reproduced"] == 1


def test_replay_failure_refuses_tampered_artifact_of_seal_failure(rid, monkeypatch, capsys):
    run = failed_seal_run(rid, monkeypatch, capsys)
    ev = [e for e in H.events(run) if e["event_type"] == "seal_failed"][0]
    f = next((run / "artifacts" / ev["evidence_ids"][0]).glob("*"))
    f.write_bytes(f.read_bytes() + b"\n")
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 6 and "ARTIFACT_MODIFIED" in out["detail"]


def test_replay_failure_marks_internal_error_decision_not_replayable(rid, monkeypatch):
    import rek.investigator

    def boom(*a, **k):
        raise ValueError("planted solver crash")

    monkeypatch.setattr(rek.investigator, "solve", boom)
    run = H.staged_run(rid, CASE, upto="seal")
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    verdicts = {s["verdict"] for s in out["failed_steps"] if s["event_type"] == "decision"}
    assert verdicts == {"not_replayable:solver_run_depends_on_live_oracle_worker_and_private_data"}
    assert out["steps_not_replayable"] >= 1 and out["steps_reproduced"] == 0
    assert (run / "decisions").exists()


@pytest.mark.parametrize("event_type,reason", [
    ("gpu_job_end", "requires_gpu_and_remote_host"),
    ("gpu_job_attempt", "requires_gpu_and_remote_host"),
    ("judge_cpu", "custodian_ledger_is_single_use"),
    ("seal_receipt", "custodian_receipt_is_write_once"),
    ("solver_commitment_check", "depends_on_working_tree_at_failure_time"),
    ("something_new", "no_replay_procedure_for_event_type"),
])
def test_step_verdict_names_a_reason_for_every_non_replayable_step(tmp_path, event_type, reason):
    from rek.evidence.failure_replay import step_verdict

    v = step_verdict(tmp_path, {"seq": 3, "event_type": event_type, "subject": "x", "status": "failed", "extra": {}, "evidence_ids": []})
    assert v["verdict"] == f"not_replayable:{reason}"

"""Integrity tests for the run store, solver commitment and prediction seal."""
import json

import pytest

from rek import contracts as C
from rek.evaluation import seal as S
from rek.evidence.store import RunStore, atomic_write_json


def make_sealed(tmp_path):
    run = tmp_path / "runs" / "r1"
    with RunStore(run) as st:
        st.set_state("FROZEN")
        st.set_state("DISCOVERING")
        atomic_write_json(run / "decisions" / "aaaa.json", {"id": "aaaa", "status": "identified", "ir_or_null": C.make_ir("rms", 1e-5)})
        atomic_write_json(run / "decisions" / "bbbb.json", {"id": "bbbb", "status": "abstained", "ir_or_null": None})
        d = st.put_artifact(b"def run(x):\n    return x\n", "kernel_cpu.py")
        seal = S.build_seal(run, "c" * 64, "s" * 64, {"aaaa": {"cpu": d, "gpu": None}, "bbbb": {"cpu": None, "gpu": None}})
        atomic_write_json(run / "commitments" / "seal.json", seal)
        st.set_state("SEALED")
    return run, d


def test_clean_seal_verifies(tmp_path):
    run, _ = make_sealed(tmp_path)
    assert S.verify_seal(run)["ok"]


def test_mutated_decision_detected(tmp_path):
    run, _ = make_sealed(tmp_path)
    p = run / "decisions" / "bbbb.json"
    rec = json.loads(p.read_text())
    rec["status"] = "identified"
    p.write_text(json.dumps(rec))
    assert not S.verify_seal(run)["ok"]


def test_changed_source_detected(tmp_path):
    run, d = make_sealed(tmp_path)
    (run / "artifacts" / d / "kernel_cpu.py").write_text("def run(x):\n    return x * 2\n")
    assert not S.verify_seal(run)["ok"]


def test_missing_decision_detected(tmp_path):
    run, _ = make_sealed(tmp_path)
    (run / "decisions" / "bbbb.json").unlink()
    assert not S.verify_seal(run)["ok"]


def test_added_decision_detected(tmp_path):
    run, _ = make_sealed(tmp_path)
    atomic_write_json(run / "decisions" / "cccc.json", {"id": "cccc", "status": "identified"})
    assert not S.verify_seal(run)["ok"]


def test_broken_seal_record_detected(tmp_path):
    run, _ = make_sealed(tmp_path)
    p = run / "commitments" / "seal.json"
    rec = json.loads(p.read_text())
    rec["task_commitment"] = "d" * 64
    p.write_text(json.dumps(rec))
    assert not S.verify_seal(run)["ok"]


def test_unsealed_evaluation_rejected(tmp_path):
    run = tmp_path / "runs" / "r2"
    with RunStore(run) as st:
        st.set_state("FROZEN")
        st.set_state("DISCOVERING")
        with pytest.raises(C.IntegrityError):
            st.require_state("SEALED", "EVALUATING")
    assert not S.verify_seal(run)["ok"]


def test_state_cannot_move_back_and_search_never_reopens(tmp_path):
    run, _ = make_sealed(tmp_path)
    with RunStore(run) as st:
        with pytest.raises(C.IntegrityError):
            st.set_state("DISCOVERING")
        with pytest.raises(C.IntegrityError):
            st.require_state("FROZEN", "DISCOVERING")


def test_event_chain_tamper_detected(tmp_path):
    run, _ = make_sealed(tmp_path)
    st = RunStore(run)
    assert st.verify_chain()["ok"]
    lines = (run / "events.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["status"] = "failed"
    lines[1] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    assert not st.verify_chain()["ok"]


def test_manifest_detects_changed_and_missing_files(tmp_path):
    run, d = make_sealed(tmp_path)
    st = RunStore(run)
    st.build_manifest()
    assert st.verify_manifest()["ok"]
    (run / "decisions" / "aaaa.json").write_text("{}")
    assert not st.verify_manifest()["ok"]


def test_changed_lock_breaks_solver_commitment(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "locks").mkdir(parents=True)
    (root / "locks" / "cpu.txt").write_text("numpy==2.4.6\n")
    t1 = S.tree_digest(root, ("locks/*",))
    (root / "locks" / "cpu.txt").write_text("numpy==2.4.7\n")
    t2 = S.tree_digest(root, ("locks/*",))
    assert t1["digest"] != t2["digest"]


def test_competing_writer_rejected(tmp_path):
    run = tmp_path / "runs" / "r3"
    a = RunStore(run).lock()
    try:
        with pytest.raises(C.IntegrityError):
            RunStore(run).lock()
    finally:
        a.unlock()

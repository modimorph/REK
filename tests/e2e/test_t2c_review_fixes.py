"""Regression tests for the independent T2 review: custodian-anchored verification, chain-bound replay evidence, one shared bundle walk and no-write-on-failure."""
import json
import shutil

import pytest

import e2e_helpers as H
from rek import contracts as C
from rek.evaluation import pipeline as P
from rek.evidence import integrity as I

CASE = [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}]
BREAK = b"\n_good_run = run\n\n\ndef run(x):\n    return _good_run(x) * 1.5\n"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    rid = H.new_run_id()
    code, _ = H.rek("dev", "--case", "rms", "--device", "cpu", "--seed", "81", "--run", f"runs/{rid}")
    assert code == 0
    backup = tmp_path_factory.mktemp("pristine")
    shutil.copytree(H.run_path(rid), backup / "run", symlinks=True)
    shutil.copytree(H.private_path(rid), backup / "private", symlinks=True)
    yield rid, backup
    H.cleanup(rid)


@pytest.fixture
def clone(pristine):
    rid, backup = pristine

    def make(keep_private=True):
        H.cleanup(rid)
        shutil.copytree(backup / "run", H.run_path(rid), symlinks=True)
        if keep_private:
            shutil.copytree(backup / "private", H.private_path(rid), symlinks=True)
        return rid, H.run_path(rid)

    yield make
    H.cleanup(rid)
    shutil.copytree(backup / "run", H.run_path(rid), symlinks=True)
    shutil.copytree(backup / "private", H.private_path(rid), symlinks=True)


@pytest.fixture
def rid():
    r = H.new_run_id()
    yield r
    H.cleanup(r)


def codes(out):
    return {f["code"] for f in out.get("integrity_failures") or out.get("failures") or []}


def reseal_changed_decision(run):
    from rek.contracts import loads_strict, record_digest, sha256_hex

    d = sorted((run / "decisions").glob("*.json"))[0]
    rec = loads_strict(d.read_bytes())
    rec["__tampered"] = True
    d.write_text(json.dumps(rec, sort_keys=True))
    seal = loads_strict((run / "commitments" / "seal.json").read_bytes())
    seal["predictions"][d.stem] = sha256_hex(d.read_bytes())
    seal["digest"] = record_digest("rek.seal", seal)
    (run / "commitments" / "seal.json").write_text(json.dumps(seal, sort_keys=True))


def assert_fails_closed(rid, run, *, wanted):
    n = (run / "events.jsonl").read_bytes()
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and out["ok"] is False and wanted in out["detail"]
    code, out = H.rek("report", "--run", f"runs/{rid}", "--rebuild")
    assert code == 6
    assert (run / "events.jsonl").read_bytes() == n
    assert not (run / "manifest.json").exists()
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6 and out["verdict"] == "INTEGRITY_FAILED" and wanted in codes(out)
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and out["ok"] is False and wanted in codes(out)
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 6


def test_b1_deleted_manifest_after_tamper_does_not_relaunder(clone):
    rid, run = clone()
    summary = json.loads((run / "summary.json").read_text())
    summary["grade"] = "forged"
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "manifest.json").unlink()
    assert_fails_closed(rid, run, wanted="MANIFEST_MISSING")


def test_b1_deleted_manifest_without_private_dir_still_fails(clone):
    rid, run = clone(keep_private=False)
    (run / "manifest.json").unlink()
    assert_fails_closed(rid, run, wanted="MANIFEST_MISSING")


def test_b1_resealed_decision_is_caught_by_custodian_receipt(clone):
    rid, run = clone()
    reseal_changed_decision(run)
    (run / "manifest.json").unlink()
    assert_fails_closed(rid, run, wanted="ANCHOR_SEAL_MISMATCH")


def test_b1_resealed_decision_with_manifest_present_is_caught_too(clone):
    rid, run = clone()
    reseal_changed_decision(run)
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6 and "ANCHOR_SEAL_MISMATCH" in codes(out)


def test_b1_manifest_replaced_by_attacker_is_caught_by_report_receipt(clone):
    rid, run = clone()
    (run / "summary.json").write_text("{}")
    (run / "manifest.json").unlink()
    P_run = run
    from rek.evidence.store import RunStore

    RunStore(P_run).build_manifest()
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6 and "ANCHOR_REPORT_MISMATCH" in codes(out)


def test_b1_truncating_the_chain_past_the_report_event_is_caught(clone):
    rid, run = clone()
    lines = (run / "events.jsonl").read_bytes().split(b"\n")
    (run / "events.jsonl").write_bytes(b"\n".join(lines[:-3]) + b"\n")
    (run / "manifest.json").unlink()
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "ANCHOR_REPORT_MISMATCH" in out["detail"]


def test_not_yet_reported_run_without_manifest_is_still_partial_not_failure(rid):
    H.staged_run(rid, CASE, upto="evaluated")
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 0 and out["verdict"] == "PARTIAL_MANIFEST_NOT_BUILT"


def test_report_writes_a_write_once_custodian_receipt(clone, pristine):
    pristine = pristine[0]
    receipts = sorted(p.name for p in (H.private_path(pristine) / "receipts").glob("report_*.json"))
    assert receipts == ["report_0001.json"]
    rec = json.loads((H.private_path(pristine) / "receipts" / receipts[0]).read_text())
    assert rec["manifest_root"] == H.read(H.run_path(pristine) / "manifest.json")["root"]


def test_m1_forged_replay_file_is_never_embedded(clone):
    rid, run = clone()
    forged = {"ok": True, "verdict": "VERIFIED", "note": "FORGED", "re_execution": [{"target": "x", "backend": "cpu", "status": "reproduced"}]}
    (run / "replay" / "verify-99999999T999999Z-1.json").write_text(json.dumps(forged))
    code, out = H.rek("report", "--run", f"runs/{rid}", "--rebuild")
    assert code == 0
    summary = H.read(run / "summary.json")
    assert summary["replay"].get("note") != "FORGED" and summary["replay"]["verdict"] == "VERIFIED"
    assert "FORGED" not in (run / "REPORT.md").read_text()


def test_m1_junk_later_replay_file_does_not_lower_the_score(clone):
    rid, run = clone()
    before = H.read(run / "summary.json")["engineering"]["points"]
    (run / "replay" / "verify-99999999T999999Z-2.json").write_text('{"ok": false, "re_execution": []}')
    code, out = H.rek("report", "--run", f"runs/{rid}", "--rebuild")
    assert code == 0 and out["points"] == before
    embedded = H.read(run / "summary.json")["replay"]
    assert embedded["re_execution"] and embedded["verdict"] == "VERIFIED"


def test_m1_modified_bound_replay_record_is_a_finding(clone):
    rid, run = clone()
    bound = [e for e in H.events(run) if e["event_type"] == "replay_recorded"][-1]
    path = run / "replay" / bound["subject"]
    d = json.loads(path.read_text())
    d["note"] = "edited"
    path.write_text(json.dumps(d))
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and "REPLAY_RECORD_MODIFIED" in codes(out)


def test_m2_deleted_case_line_blocks_failure_replay(rid, monkeypatch):
    from rek.emit import cpu

    original = cpu.render_cpu
    monkeypatch.setattr(cpu, "render_cpu", lambda ir: original(ir) + BREAK)
    run = H.staged_run(rid, CASE, upto="report")
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 0 and out["recorded_case_failures"] > 0
    f = next((run / "results" / "cases_cpu").glob("*.jsonl"))
    f.write_bytes(b"\n".join(f.read_bytes().split(b"\n")[1:]))
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 6 and "MANIFEST_FILE_MODIFIED" in out["detail"]


@pytest.mark.parametrize("name", [".injected.jsonl", "x.partial.jsonl"])
def test_m3_planted_hidden_or_partial_case_file_is_a_finding(clone, name):
    rid, run = clone()
    f = next((run / "results" / "cases_cpu").glob("*.jsonl"))
    (f.parent / name).write_bytes(f.read_bytes().split(b"\n")[0] + b"\n")
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and "MANIFEST_FILE_EXTRA" in codes(out)
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 6


def test_m3_planted_symlink_is_a_finding(clone, tmp_path):
    rid, run = clone()
    target = tmp_path / "evil.json"
    target.write_text('{"x": 1}')
    (run / "checks" / "planted.json").symlink_to(target)
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and "BUNDLE_SYMLINK" in codes(out)
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6


def test_m3_symlink_replacing_a_manifest_file_is_a_finding(clone, tmp_path):
    rid, run = clone()
    real = run / "challenge.json"
    copy = tmp_path / "challenge.json"
    copy.write_bytes(real.read_bytes())
    real.unlink()
    real.symlink_to(copy)
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and "BUNDLE_SYMLINK" in codes(out)


def test_m4_zero_reexecutions_when_replay_vectors_are_gone_fails(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    for f in (run / "checks").glob("replay_*.npz"):
        f.unlink()
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6 and out["verdict"] == "INTEGRITY_FAILED" and "REPLAY_VECTORS_MISSING" in codes(out)
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6


def test_m5_report_does_not_append_to_a_broken_chain(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    lines = (run / "events.jsonl").read_bytes().split(b"\n")
    lines[5] = lines[5].replace(b'"utc":"2', b'"utc":"3', 1)
    (run / "events.jsonl").write_bytes(b"\n".join(lines))
    before = (run / "events.jsonl").read_bytes()
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "CHAIN_DIGEST_MISMATCH" in out["detail"]
    assert (run / "events.jsonl").read_bytes() == before and not (run / "manifest.json").exists()


def test_m5_report_does_not_run_on_a_failed_seal_receipt_before_the_manifest_exists(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    reseal_changed_decision(run)
    before = (run / "events.jsonl").read_bytes()
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "ANCHOR_SEAL_MISMATCH" in out["detail"]
    assert (run / "events.jsonl").read_bytes() == before


def test_minor_malformed_manifest_entry_is_a_classified_failure_not_a_traceback(clone):
    rid, run = clone()
    m = H.read(run / "manifest.json")
    m["files"][sorted(m["files"])[0]] = "zz"
    (run / "manifest.json").write_text(json.dumps(m))
    for cmd in (["audit"], ["report"]):
        code, out = H.rek(*cmd, "--run", f"runs/{rid}")
        assert code == 6 and out["ok"] is False
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert "MANIFEST_UNREADABLE" in codes(out)


def test_minor_manifest_key_escaping_the_bundle_is_rejected(clone):
    rid, run = clone()
    m = H.read(run / "manifest.json")
    m["files"]["../../../etc/hosts"] = {"sha256": "0" * 64, "bytes": 1}
    (run / "manifest.json").write_text(json.dumps(m))
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and "MANIFEST_UNREADABLE" in codes(out)


def test_minor_same_length_corrupt_last_record_is_corrupt_not_truncated(clone, tmp_path):
    rid, run = clone()
    raw = (run / "events.jsonl").read_bytes()
    lines = raw.rstrip(b"\n").split(b"\n")
    lines[-1] = b"[" + lines[-1][1:]
    mutated = b"\n".join(lines) + b"\n"
    assert len(mutated) == len(raw)
    (run / "events.jsonl").write_bytes(mutated)
    assert [f["code"] for f in I.check_chain(run)["failures"]] == ["EVENTS_CORRUPT_RECORD"]


def test_minor_needs_private_has_its_own_exit_code(rid, monkeypatch):
    from rek.emit import cpu

    original = cpu.render_cpu
    monkeypatch.setattr(cpu, "render_cpu", lambda ir: original(ir) + BREAK)
    H.staged_run(rid, CASE, upto="evaluated")
    private = H.private_path(rid)
    shutil.move(str(private), str(private) + ".away")
    try:
        code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    finally:
        shutil.move(str(private) + ".away", str(private))
    assert code == C.EXIT_NEEDS_PRIVATE == 7 and out["needs_private"] > 0 and out["ok"] is False


def drop_receipts(rid, *prefixes):
    for f in (H.private_path(rid) / "receipts").glob("*.json"):
        if f.name.startswith(prefixes):
            f.unlink()


def drop_last_events(run, n):
    lines = (run / "events.jsonl").read_bytes().rstrip(b"\n").split(b"\n")
    (run / "events.jsonl").write_bytes(b"\n".join(lines[:-n]) + b"\n")


def pin_for(run):
    lines = [x for x in (run / "events.jsonl").read_bytes().split(b"\n") if x.strip()]
    man = H.read(run / "manifest.json")
    return {"manifest_root": man["root"], "manifest_files": len(man["files"]), "events_count": len(lines), "events_head": json.loads(lines[-1])["digest"]}


def test_r1_pinned_legacy_bundle_cannot_be_laundered_by_dropping_the_report_event(clone, monkeypatch):
    rid, run = clone()
    drop_receipts(rid, "report_", "intent_")
    pin = pin_for(run)
    monkeypatch.setattr(I, "load_pinned", lambda: {rid: pin})
    assert P.replay(run, strict=True)["verdict"] == "VERIFIED"
    summary = json.loads((run / "summary.json").read_text())
    summary["grade"] = "forged"
    (run / "summary.json").write_text(json.dumps(summary))
    drop_last_events(run, 1)
    (run / "manifest.json").unlink()
    with pytest.raises(C.IntegrityError, match="ANCHOR_PINNED_MISMATCH"):
        P.report(run)
    assert not list((H.private_path(rid) / "receipts").glob("report_*.json"))
    assert P.replay(run, strict=True)["verdict"] == "INTEGRITY_FAILED"


def test_r1_pinned_run_refuses_rebuild(clone, monkeypatch):
    rid, run = clone()
    monkeypatch.setattr(I, "load_pinned", lambda: {rid: pin_for(run)})
    with pytest.raises(C.IntegrityError, match="pinned"):
        P.report(run, rebuild=True)


def test_r1_committed_pin_matches_the_v1_final_bundle_summary():
    pin = I.load_pinned()["final-20261215T214629Z"]
    assert pin["manifest_root"].startswith("7226e2fcf68beaeefc74f58f4de19cf9d518b45de702d9d12083b9dbc1772e43"[:8]) and pin["manifest_files"] == 197 and pin["events_count"] == 55
    assert pin["manifest_root"] in (H.ROOT / "results" / "SUMMARY.md").read_text()


def test_r1_results_receipt_chain_position_blocks_first_report_receipt_after_event_removal(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    drop_last_events(run, 2)
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "ANCHOR_CHAIN_TRUNCATED" in out["detail"]
    assert not list((H.private_path(rid) / "receipts").glob("report_*.json"))


def test_r1_intent_receipt_precedes_the_report_event(clone):
    rid, run = clone()
    rec = json.loads((H.private_path(rid) / "receipts" / "intent_0001.json").read_text())
    events = H.events(run)
    idx = [e["event_type"] for e in events].index("report")
    assert rec["events_count"] == idx and rec["events_head"] == events[idx - 1]["digest"]


def test_r1_crash_after_report_event_is_recoverable(clone):
    rid, run = clone()
    (H.private_path(rid) / "receipts" / "report_0001.json").unlink()
    (run / "manifest.json").unlink()
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 0 and out["already_reported"] is False
    assert (H.private_path(rid) / "receipts" / "report_0001.json").is_file()
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 0 and out["verdict"] == "VERIFIED"


def test_r2_copy_under_a_new_name_is_refused(clone):
    rid, run = clone()
    other = H.new_run_id()
    shutil.copytree(run, H.run_path(other), symlinks=True)
    try:
        for cmd in (["replay", "--verify", "--strict"], ["audit"]):
            code, out = H.rek(cmd[0], "--run", f"runs/{other}", *cmd[1:])
            assert code == 6 and "RUN_ID_MISMATCH" in codes(out)
        (H.run_path(other) / "manifest.json").unlink()
        code, out = H.rek("report", "--run", f"runs/{other}")
        assert code == 6 and "RUN_ID_MISMATCH" in out["detail"]
    finally:
        shutil.rmtree(H.run_path(other), ignore_errors=True)


def test_r2_strict_replay_without_any_anchor_does_not_verify(clone):
    rid, run = clone(keep_private=False)
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 4 and out["verdict"] == "VERIFIED_UNANCHORED" and out["ok"] is False
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 0 and out["verdict"] == "VERIFIED_UNANCHORED"


def test_r3_suffixed_report_keeps_the_bundle_verified(clone):
    rid, run = clone()
    code, out = H.rek("report", "--run", f"runs/{rid}", "--suffix", "x")
    assert code == 0
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"] is True
    assert (run / "replay" / "REPORT.x.md").is_file() and not (run / "REPORT.x.md").exists()


def test_r3_legacy_root_level_suffixed_files_are_quarantined_by_report(clone):
    rid, run = clone()
    (run / "REPORT.x.md").write_text("x")
    (run / "summary.x.json").write_text("{}")
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 0 and out["already_reported"] is True
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 0
    assert (run / "replay" / "quarantined-REPORT.x.md").is_file()


def crash_report_after_event(rid):
    import subprocess
    import sys

    code = (
        "import os, signal, sys\n"
        f"sys.path[:0] = [{str(H.ROOT / 'src')!r}, {str(H.ROOT)!r}]\n"
        "from pathlib import Path\n"
        "from rek.evaluation import pipeline as P\n"
        "from rek.evidence.store import RunStore\n"
        "RunStore.build_manifest = lambda self: os.kill(os.getpid(), signal.SIGKILL)\n"
        f"P.report(Path({str(H.run_path(rid))!r}))\n"
    )
    return subprocess.run([sys.executable, "-c", code], cwd=H.ROOT, capture_output=True, text=True, timeout=300).returncode


def test_n1_real_crash_then_tamper_cannot_be_recovered_into_a_receipt(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    assert crash_report_after_event(rid) == -9
    receipts = H.private_path(rid) / "receipts"
    assert not (run / "manifest.json").exists() and (receipts / "intent_0001.json").is_file() and not list(receipts.glob("report_*.json"))
    assert H.events(run)[-1]["event_type"] == "report"
    target = run / "devices.json"
    target.write_text(target.read_text() + " ")
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "ANCHOR_REPORT_MISMATCH" in out["detail"]
    assert not (run / "manifest.json").exists() and not list(receipts.glob("report_*.json"))
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 6


def test_n1_real_crash_then_untouched_recovery_reproduces_the_intended_root(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    assert crash_report_after_event(rid) == -9
    receipts = H.private_path(rid) / "receipts"
    intended = json.loads((receipts / "intent_0001.json").read_text())["manifest_root"]
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 0 and out["recovered"] is True and out["manifest_root"] == intended
    assert json.loads((receipts / "report_0001.json").read_text())["manifest_root"] == intended
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 0 and out["verdict"] == "VERIFIED"


def test_n2_symlinked_replay_dir_is_refused_and_nothing_is_moved_outside(clone, tmp_path):
    rid, run = clone()
    outside = tmp_path / "outside"
    shutil.move(str(run / "replay"), str(outside))
    (run / "replay").symlink_to(outside)
    (run / "REPORT.x.md").write_text("x")
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6 and "BUNDLE_SYMLINK" in out["detail"]
    assert (run / "REPORT.x.md").is_file() and not list(outside.glob("quarantined-*"))


def test_n2_suffixed_files_are_not_moved_when_the_bundle_fails_verification(clone):
    rid, run = clone()
    (run / "REPORT.x.md").write_text("x")
    (run / "challenge.json").write_text((run / "challenge.json").read_text() + " ")
    code, out = H.rek("report", "--run", f"runs/{rid}")
    assert code == 6
    assert (run / "REPORT.x.md").is_file() and not (run / "replay" / "quarantined-REPORT.x.md").exists()

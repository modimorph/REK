"""Unit tests for the explicit bundle audit and for the distinct failure code of each corruption kind."""
import json
import shutil

import pytest

from rek import contracts as C
from rek.evaluation import seal as S
from rek.evidence import integrity as I
from rek.evidence.store import RunStore, atomic_write_json


def make_bundle(tmp_path):
    run = tmp_path / "runs" / "r1"
    with RunStore(run) as st:
        st.set_state("FROZEN")
        st.set_state("DISCOVERING")
        atomic_write_json(run / "decisions" / "aaaa.json", {"id": "aaaa", "status": "identified", "ir_or_null": C.make_ir("rms", 1e-5)})
        d = st.put_artifact(b"def run(x):\n    return x\n", "kernel_cpu.py")
        seal = S.build_seal(run, "c" * 64, "s" * 64, {"aaaa": {"cpu": d, "gpu": None}})
        atomic_write_json(run / "commitments" / "seal.json", seal)
        st.set_state("SEALED")
        (run / "notes").mkdir()
        (run / "notes" / "one.txt").write_text("one")
        (run / "notes" / "two.txt").write_text("two")
        st.build_manifest()
    return run, d


def codes(report):
    return sorted(f["code"] for f in report["failures"])


def test_clean_bundle_audits_ok(tmp_path):
    run, _ = make_bundle(tmp_path)
    a = I.audit_manifest(run)
    assert a["ok"] is True and a["status"] == "verified"
    assert a["missing"] == a["modified"] == a["extra"] == a["renamed"] == []


def test_audit_without_manifest_is_not_ok(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "manifest.json").unlink()
    a = I.audit_manifest(run)
    assert a["status"] == "not_built" and a["ok"] is None


def test_audit_lists_extra_file(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "planted.txt").write_text("x")
    a = I.audit_manifest(run)
    assert a["ok"] is False
    assert [e["file"] for e in a["extra"]] == ["notes/planted.txt"]
    assert codes(a) == ["MANIFEST_FILE_EXTRA"]


def test_audit_lists_missing_file(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "one.txt").unlink()
    a = I.audit_manifest(run)
    assert [m["file"] for m in a["missing"]] == ["notes/one.txt"]
    assert codes(a) == ["MANIFEST_FILE_MISSING"]


def test_audit_lists_modified_file(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "two.txt").write_text("TWO")
    a = I.audit_manifest(run)
    assert [m["file"] for m in a["modified"]] == ["notes/two.txt"]
    assert codes(a) == ["MANIFEST_FILE_MODIFIED"]


def test_audit_lists_renamed_file_not_as_missing_plus_extra(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "one.txt").rename(run / "notes" / "uno.txt")
    a = I.audit_manifest(run)
    assert a["renamed"] == [{"from": "notes/one.txt", "to": "notes/uno.txt", "sha256": a["renamed"][0]["sha256"]}]
    assert a["missing"] == [] and a["extra"] == []
    assert codes(a) == ["MANIFEST_FILE_RENAMED"]


def test_audit_reports_all_four_kinds_at_once(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "one.txt").rename(run / "notes" / "uno.txt")
    (run / "notes" / "two.txt").write_text("changed")
    (run / "notes" / "extra.txt").write_text("new")
    (run / "decisions" / "aaaa.json").unlink()
    a = I.audit_manifest(run)
    assert len(a["renamed"]) == len(a["modified"]) == len(a["extra"]) == len(a["missing"]) == 1


def test_audit_detects_manifest_root_tamper(tmp_path):
    run, _ = make_bundle(tmp_path)
    man = json.loads((run / "manifest.json").read_text())
    man["files"]["notes/one.txt"]["bytes"] = 999
    (run / "manifest.json").write_text(json.dumps(man))
    assert codes(I.audit_manifest(run)) == ["MANIFEST_ROOT_MISMATCH"]


def test_unreadable_manifest(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "manifest.json").write_bytes(b'{"files": {')
    assert codes(I.audit_manifest(run)) == ["MANIFEST_UNREADABLE"]


def test_store_verify_manifest_now_flags_extra_files(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "notes" / "planted.txt").write_text("x")
    assert RunStore(run).verify_manifest()["ok"] is False


def test_truncated_event_log_is_explicit(tmp_path):
    run, _ = make_bundle(tmp_path)
    raw = (run / "events.jsonl").read_bytes()
    (run / "events.jsonl").write_bytes(raw[:-40])
    assert codes(I.check_chain(run)) == ["EVENTS_TRUNCATED"]


def test_corrupt_middle_record_is_distinct_from_truncation(tmp_path):
    run, _ = make_bundle(tmp_path)
    lines = (run / "events.jsonl").read_bytes().split(b"\n")
    lines[1] = lines[1][:20]
    (run / "events.jsonl").write_bytes(b"\n".join(lines))
    assert codes(I.check_chain(run)) == ["EVENTS_CORRUPT_RECORD"]


def test_bad_chain_link(tmp_path):
    run, _ = make_bundle(tmp_path)
    lines = (run / "events.jsonl").read_text().splitlines()
    rec = json.loads(lines[2])
    rec["prev_digest"] = "0" * 64
    rec["digest"] = C.record_digest("rek.event", {k: v for k, v in rec.items() if k != "digest"})
    lines[2] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    assert codes(I.check_chain(run)) == ["CHAIN_BROKEN_LINK"]


def test_event_content_edit_is_digest_mismatch(tmp_path):
    run, _ = make_bundle(tmp_path)
    lines = (run / "events.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["status"] = "failed"
    lines[1] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    assert codes(I.check_chain(run)) == ["CHAIN_DIGEST_MISMATCH"]


def test_dropped_event_is_sequence_gap(tmp_path):
    run, _ = make_bundle(tmp_path)
    lines = (run / "events.jsonl").read_text().splitlines()
    del lines[1]
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    assert codes(I.check_chain(run)) == ["CHAIN_SEQUENCE_GAP"]


def test_missing_event_log(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "events.jsonl").unlink()
    assert codes(I.check_chain(run)) == ["EVENTS_MISSING"]


def test_missing_seal(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "commitments" / "seal.json").unlink()
    assert codes(I.check_seal(run)) == ["SEAL_MISSING"]


def test_unreadable_seal(tmp_path):
    run, _ = make_bundle(tmp_path)
    (run / "commitments" / "seal.json").write_bytes(b'{"digest": ')
    assert codes(I.check_seal(run)) == ["SEAL_UNREADABLE"]


def test_flipped_artifact_byte(tmp_path):
    run, d = make_bundle(tmp_path)
    p = run / "artifacts" / d / "kernel_cpu.py"
    raw = bytearray(p.read_bytes())
    raw[5] ^= 0x01
    p.write_bytes(bytes(raw))
    assert codes(I.check_seal(run)) == ["ARTIFACT_MODIFIED"]
    assert codes(I.audit_manifest(run)) == ["MANIFEST_FILE_MODIFIED"]


def test_deleted_artifact(tmp_path):
    run, d = make_bundle(tmp_path)
    shutil.rmtree(run / "artifacts" / d)
    assert codes(I.check_seal(run)) == ["ARTIFACT_MISSING"]


def test_changed_decision_is_seal_difference(tmp_path):
    run, _ = make_bundle(tmp_path)
    atomic_write_json(run / "decisions" / "aaaa.json", {"id": "aaaa", "status": "abstained", "ir_or_null": None})
    assert codes(I.check_seal(run)) == ["SEAL_DECISIONS_DIFFER"]


def test_every_corruption_kind_has_its_own_code(tmp_path):
    seen = set()
    for name, mutate, check in [
        ("trunc", lambda r, d: (r / "events.jsonl").write_bytes((r / "events.jsonl").read_bytes()[:-40]), I.check_chain),
        ("seal", lambda r, d: (r / "commitments" / "seal.json").unlink(), I.check_seal),
        ("artifact", lambda r, d: (r / "artifacts" / d / "kernel_cpu.py").write_bytes(b"x"), I.check_seal),
        ("extra", lambda r, d: (r / "zz.txt").write_text("x"), I.audit_manifest),
    ]:
        run, d = make_bundle(tmp_path / name)
        mutate(run, d)
        c = codes(check(run))
        assert len(c) == 1
        seen.add(c[0])
    assert len(seen) == 4

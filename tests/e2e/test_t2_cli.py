"""End-to-end CLI tests for report and replay ordering, the audit command, corruption exit codes and failure replay."""
import json

import e2e_helpers as H

CASE = [{"family": "rms", "params": {"epsilon": H.TRUE_EPS}}]


def dev(rid):
    code, _ = H.rek("dev", "--case", "rms", "--device", "cpu", "--seed", "81", "--run", f"runs/{rid}")
    assert code == 0
    return H.run_path(rid)


def test_replay_before_report_is_partial_not_silent(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 0
    assert out["verdict"] == "PARTIAL_MANIFEST_NOT_BUILT" and out["complete"] is False and out["manifest_status"] == "not_built"
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 4 and out["ok"] is False and out["verdict"] == "PARTIAL_MANIFEST_NOT_BUILT"


def test_report_embeds_its_own_chain_bound_replay_and_replay_keeps_root(rid):
    run = H.staged_run(rid, CASE, upto="evaluated")
    code, rep = H.rek("report", "--run", f"runs/{rid}")
    assert code == 0 and rep["replay_embedded"] is True
    assert H.read(run / "summary.json")["replay_embedded"] is True
    assert [e for e in H.events(run) if e["event_type"] == "replay_recorded"]
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 0 and out["verdict"] == "VERIFIED" and out["complete"] is True
    assert H.read(run / "manifest.json")["root"] == rep["manifest_root"]


def test_report_is_idempotent_and_adds_no_events(rid):
    run = dev(rid)
    root = H.read(run / "manifest.json")["root"]
    n = len(H.events(run))
    for _ in range(2):
        code, out = H.rek("report", "--run", f"runs/{rid}")
        assert code == 0 and out["already_reported"] is True and out["manifest_root"] == root
    assert len(H.events(run)) == n and H.read(run / "manifest.json")["root"] == root


def test_report_refuses_to_launder_a_tampered_bundle(rid):
    run = dev(rid)
    root = H.read(run / "manifest.json")["root"]
    art = H.sealed_artifact(run)
    art.write_bytes(art.read_bytes() + b"\n")
    for extra in ([], ["--rebuild"]):
        code, out = H.rek("report", "--run", f"runs/{rid}", *extra)
        assert code == 6 and out["ok"] is False and "MANIFEST_FILE_MODIFIED" in out["detail"]
    assert H.read(run / "manifest.json")["root"] == root


def test_report_rebuild_on_intact_bundle_logs_event(rid):
    run = dev(rid)
    code, out = H.rek("report", "--run", f"runs/{rid}", "--rebuild")
    assert code == 0 and out["already_reported"] is False
    assert [e for e in H.events(run) if e["event_type"] == "report"][-1]["extra"]["rebuild"] is True
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify", "--strict")
    assert code == 0 and out["verdict"] == "VERIFIED"


def test_audit_command_lists_extra_missing_modified_renamed(rid):
    run = dev(rid)
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"] is True
    (run / "planted.txt").write_text("x")
    (run / "observations").rename(run / "obs_moved")
    next((run / "decisions").glob("*.json")).write_text("{}")
    (run / "challenge.json").unlink()
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 6 and out["ok"] is False
    assert [e["file"] for e in out["extra"]] == ["planted.txt"]
    assert out["modified"] and out["missing"] and out["renamed"]
    assert all(r["to"].startswith("obs_moved/") for r in out["renamed"])


def test_audit_without_manifest_is_not_a_pass(rid):
    H.staged_run(rid, CASE, upto="evaluated")
    code, out = H.rek("audit", "--run", f"runs/{rid}")
    assert code == 4 and out["ok"] is False and out["manifest_status"] == "not_built"


def failure_codes(out):
    return sorted({f["code"] for f in out["integrity_failures"]})


def test_truncated_events_gives_exit_6_and_truncated_code(rid):
    run = dev(rid)
    raw = (run / "events.jsonl").read_bytes()
    (run / "events.jsonl").write_bytes(raw[:-30])
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6 and out["verdict"] == "INTEGRITY_FAILED"
    assert "EVENTS_TRUNCATED" in failure_codes(out)


def test_flipped_artifact_byte_gives_exit_6_artifact_code(rid):
    run = dev(rid)
    art = H.sealed_artifact(run)
    raw = bytearray(art.read_bytes())
    raw[-1] ^= 1
    art.write_bytes(bytes(raw))
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6 and "ARTIFACT_MODIFIED" in failure_codes(out) and "MANIFEST_FILE_MODIFIED" in failure_codes(out)


def test_missing_seal_gives_exit_6_seal_code(rid):
    run = dev(rid)
    (run / "commitments" / "seal.json").unlink()
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6 and "SEAL_MISSING" in failure_codes(out)


def test_bad_chain_link_gives_exit_6_chain_code(rid):
    run = dev(rid)
    lines = (run / "events.jsonl").read_text().splitlines()
    rec = json.loads(lines[3])
    rec["prev_digest"] = "f" * 64
    lines[3] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6
    assert set(failure_codes(out)) & {"CHAIN_BROKEN_LINK", "CHAIN_DIGEST_MISMATCH"}


def test_corrupt_replay_inputs_is_explicit_not_a_crash(rid):
    run = dev(rid)
    (run / "checks" / "replay_inputs.npz").write_bytes(b"not an npz")
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 6
    assert {"MANIFEST_FILE_MODIFIED", "REPLAY_EVIDENCE_UNREADABLE"} <= set(failure_codes(out))


RAISE_ON_WIDE = b"\n_good_run = run\n\n\ndef run(x):\n    if x.shape[1] == 4096:\n        raise RuntimeError('planted')\n    return _good_run(x)\n"


def broken_cpu(monkeypatch, body):
    from rek.emit import cpu

    original = cpu.render_cpu
    monkeypatch.setattr(cpu, "render_cpu", lambda ir: original(ir) + body)


def test_failure_replay_reproduces_numeric_mismatch(rid, monkeypatch):
    broken_cpu(monkeypatch, b"\n_good_run = run\n\n\ndef run(x):\n    return _good_run(x) * 1.5\n")
    run = H.staged_run(rid, CASE, upto="evaluated")
    cases = [json.loads(line) for line in (run / "results" / "cases_cpu").glob("*.jsonl").__next__().read_text().splitlines()]
    cases = [c for c in cases if c["pass"] is False]
    assert cases and all(c["failure_class"] == "numeric_mismatch" for c in cases)
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"] is True and out["status"] == "all_reproduced"
    assert out["recorded_case_failures"] == len(cases) == out["reproduced"]
    assert {c["replayed_class"] for c in out["cases"]} == {"numeric_mismatch"}


def test_failure_replay_reproduces_runtime_error(rid, monkeypatch):
    broken_cpu(monkeypatch, RAISE_ON_WIDE)
    run = H.staged_run(rid, CASE, upto="evaluated")
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 0 and {c["failure_class"] for c in out["cases"]} == {"runtime_error"}
    assert {c["replayed_class"] for c in out["cases"]} == {"runtime_error"} and out["reproduced"] == out["recorded_case_failures"] > 0


def test_failure_replay_without_private_is_not_a_pass(rid, monkeypatch):
    import shutil

    broken_cpu(monkeypatch, RAISE_ON_WIDE)
    H.staged_run(rid, CASE, upto="evaluated")
    shutil.rmtree(H.private_path(rid))
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 7 and out["ok"] is False and {c["status"] for c in out["cases"]} == {"needs_private"}


def test_failure_replay_refuses_tampered_seal_artifact(rid, monkeypatch):
    broken_cpu(monkeypatch, RAISE_ON_WIDE)
    run = H.staged_run(rid, CASE, upto="evaluated")
    art = H.sealed_artifact(run)
    art.write_bytes(art.read_bytes() + b"\n")
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 6 and "ARTIFACT_MODIFIED" in out["detail"]


def test_failure_replay_on_clean_run_reports_no_failures(rid):
    dev(rid)
    code, out = H.rek("replay-failure", "--run", f"runs/{rid}")
    assert code == 0 and out["status"] == "no_cpu_case_failures_recorded"

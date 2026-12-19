"""Every failure code in the registry has a trigger, and each trigger yields its own code."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))

import e2e_helpers as H  # noqa: E402
from rek.contracts import loads_strict, record_digest  # noqa: E402
from rek.evaluation import pipeline as P  # noqa: E402
from rek.evidence import integrity as I  # noqa: E402


def edit_events(run, fn):
    lines = (run / "events.jsonl").read_bytes().split(b"\n")
    (run / "events.jsonl").write_bytes(b"\n".join(fn(lines)))


def sealed_artifact(run):
    return H.sealed_artifact(run)


def tamper_seal(run, fn):
    p = run / "commitments" / "seal.json"
    seal = loads_strict(p.read_bytes())
    fn(seal)
    p.write_text(json.dumps(seal, sort_keys=True))


def set_manifest(run, fn):
    p = run / "manifest.json"
    m = json.loads(p.read_text())
    fn(m)
    p.write_text(json.dumps(m))


def flip(path):
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))


def modify_decision(run):
    d = sorted((run / "decisions").glob("*.json"))[0]
    d.write_text(d.read_text() + " ")


def reseal(run):
    d = sorted((run / "decisions").glob("*.json"))[0]
    rec = loads_strict(d.read_bytes())
    rec["__t"] = 1
    d.write_text(json.dumps(rec, sort_keys=True))

    def f(seal):
        from rek.contracts import sha256_hex

        seal["predictions"][d.stem] = sha256_hex(d.read_bytes())
        seal["digest"] = record_digest("rek.seal", seal)

    tamper_seal(run, f)


def corrupt_middle(lines):
    lines[1] = lines[1][:20]
    return lines


def break_link(lines):
    rec = json.loads(lines[3])
    rec["prev_digest"] = "f" * 64
    lines[3] = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
    return lines


def change_utc(lines):
    lines[4] = lines[4].replace(b'"utc":"2', b'"utc":"3', 1)
    return lines


def make_receipt_garbage(run, priv):
    (priv / "receipts" / "report_0002.json").write_bytes(b"not json")


TRIGGERS = {
    "EVENTS_MISSING": lambda r, p: (r / "events.jsonl").unlink(),
    "EVENTS_TRUNCATED": lambda r, p: (r / "events.jsonl").write_bytes((r / "events.jsonl").read_bytes()[:-30]),
    "EVENTS_CORRUPT_RECORD": lambda r, p: edit_events(r, corrupt_middle),
    "CHAIN_SEQUENCE_GAP": lambda r, p: edit_events(r, lambda L: L[:3] + L[4:]),
    "CHAIN_BROKEN_LINK": lambda r, p: edit_events(r, break_link),
    "CHAIN_DIGEST_MISMATCH": lambda r, p: edit_events(r, change_utc),
    "SEAL_MISSING": lambda r, p: (r / "commitments" / "seal.json").unlink(),
    "SEAL_UNREADABLE": lambda r, p: (r / "commitments" / "seal.json").write_bytes(b"{"),
    "SEAL_DIGEST_MISMATCH": lambda r, p: tamper_seal(r, lambda s: s.update(extra_field=1)),
    "SEAL_DECISIONS_DIFFER": lambda r, p: modify_decision(r),
    "ARTIFACT_MODIFIED": lambda r, p: flip(sealed_artifact(r)),
    "ARTIFACT_MISSING": lambda r, p: sealed_artifact(r).unlink(),
    "MANIFEST_UNREADABLE": lambda r, p: (r / "manifest.json").write_bytes(b'{"files": {'),
    "MANIFEST_ROOT_MISMATCH": lambda r, p: set_manifest(r, lambda m: m.update(root="0" * 64)),
    "MANIFEST_FILE_MODIFIED": lambda r, p: (r / "challenge.json").write_text((r / "challenge.json").read_text() + " "),
    "MANIFEST_FILE_MISSING": lambda r, p: (r / "challenge.json").unlink(),
    "MANIFEST_FILE_EXTRA": lambda r, p: (r / "planted.txt").write_text("x"),
    "MANIFEST_FILE_RENAMED": lambda r, p: (r / "challenge.json").rename(r / "challenge_moved.json"),
    "REPLAY_EVIDENCE_UNREADABLE": lambda r, p: (r / "checks" / "replay_inputs.npz").write_bytes(b"not an npz"),
    "MANIFEST_MISSING": lambda r, p: (r / "manifest.json").unlink(),
    "BUNDLE_SYMLINK": lambda r, p: (r / "checks" / "link.json").symlink_to(r / "challenge.json"),
    "ANCHOR_SEAL_MISMATCH": lambda r, p: reseal(r),
    "ANCHOR_RESULTS_MISMATCH": lambda r, p: (r / "results" / "targets.json").write_text((r / "results" / "targets.json").read_text() + " "),
    "ANCHOR_REPORT_MISMATCH": lambda r, p: (r / "manifest.json").write_text((r / "manifest.json").read_text() + " "),
    "ANCHOR_UNREADABLE": lambda r, p: make_receipt_garbage(r, p),
    "REPLAY_RECORD_MODIFIED": lambda r, p: next((r / "replay").glob("verify-*.json")).write_text("{}"),
    "RUN_ID_MISMATCH": lambda r, p: set_manifest(r, lambda m: m.update(run_id="other")),
    "ANCHOR_CHAIN_TRUNCATED": lambda r, p: edit_events(r, lambda L: L[:-7] + [b""]),
    "ANCHOR_PINNED_MISMATCH": lambda r, p: edit_events(r, lambda L: L[:-3] + [b""]),
    "REPLAY_VECTORS_MISSING": lambda r, p: [f.unlink() for f in (r / "checks").glob("replay_*.npz")],
}


@pytest.fixture(scope="module")
def pristine():
    rid = H.new_run_id()
    code, _ = H.rek("dev", "--case", "rms", "--device", "cpu", "--seed", "81", "--run", f"runs/{rid}")
    assert code == 0
    yield rid
    H.cleanup(rid)


def test_every_registered_code_has_a_trigger():
    assert set(TRIGGERS) == set(I.CODES)
    assert len(I.CODES) == len(set(I.CODES)) == 30


@pytest.mark.parametrize("code", sorted(TRIGGERS))
def test_each_corruption_yields_its_own_code(code, pristine, tmp_path, monkeypatch):
    run = tmp_path / "runs" / pristine
    priv = tmp_path / "private" / pristine
    shutil.copytree(H.run_path(pristine), run, symlinks=True)
    shutil.copytree(H.private_path(pristine), priv, symlinks=True)
    if code == "ANCHOR_PINNED_MISMATCH":
        lines = [x for x in (run / "events.jsonl").read_bytes().split(b"\n") if x.strip()]
        pin = {"manifest_root": loads_strict((run / "manifest.json").read_bytes())["root"], "manifest_files": len(loads_strict((run / "manifest.json").read_bytes())["files"]), "events_count": len(lines), "events_head": loads_strict(lines[-1])["digest"]}
        monkeypatch.setattr(I, "load_pinned", lambda: {pristine: pin})
    TRIGGERS[code](run, priv)
    out = P.replay(run, private=priv)
    got = {f["code"] for f in out["integrity_failures"]}
    assert code in got, (code, got)
    assert out["verdict"] == "INTEGRITY_FAILED"

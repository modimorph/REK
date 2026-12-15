"""Challenge tests: final composition, opaque IDs, permissions, commitment verification and tamper detection, development determinism."""
import json
import re
import stat

import pytest

from custodian import challenge, judge, manifest
from rek.contracts import CONTRACT, FAMILIES, canonical_json


@pytest.fixture
def final(tmp_path):
    private = tmp_path / "priv"
    public = challenge.create_final(private, tmp_path / "pub")
    return private, public, tmp_path


def test_final_composition(final):
    private, public, _ = final
    m = manifest.load_manifest(private)
    assert len(public["ids"]) == 16 and len(set(public["ids"])) == 16
    assert all(re.fullmatch(r"[0-9a-f]{16}", t) for t in public["ids"])
    kinds = [m["targets"][t]["kind"] for t in public["ids"]]
    assert kinds.count("supported") == 12 and kinds.count("control") == 4
    names = sorted(m["targets"][t]["name"] for t in m["targets"] if m["targets"][t]["kind"] == "supported")
    assert names == sorted(["rms"] * 2 + ["layer"] * 2 + ["l2"] * 2 + ["rms_out"] * 2 + ["softmax", "silu", "gelu_exact", "gelu_tanh"])
    for fam in ("rms", "layer", "l2", "rms_out"):
        eps = sorted(e["params"]["epsilon"] for e in m["targets"].values() if e["name"] == fam)
        assert 1e-7 <= eps[0] < 1e-5 <= eps[1] <= 1e-3
    controls = {e["name"]: e["params"] for e in m["targets"].values() if e["kind"] == "control"}
    assert set(controls) == {"reverse", "affine", "square", "gain_norm"}
    assert 0.2 <= controls["affine"]["offset"] <= 0.8 and 0.5 <= controls["affine"]["slope"] <= 1.5
    assert 1.3 <= controls["gain_norm"]["gain"] <= 1.8 and 1e-7 <= controls["gain_norm"]["epsilon"] <= 1e-3


def test_public_file_has_no_labels_and_exact_worker(final):
    private, public, tmp = final
    text = (tmp / "pub" / "challenge.json").read_text()
    assert json.loads(text) == public
    for word in list(FAMILIES) + ["reverse", "affine", "square", "gain_norm", "epsilon", "slope"]:
        assert f'"{word}"' not in text
    assert public["contract"] == CONTRACT.to_json()
    assert public["worker"] == [".venv/bin/python", "-I", "custodian/oracle_worker.py", "--run-id", private.name]
    assert str(private) not in text and str(tmp) not in text
    assert public["mode"] == "final" and public["protocol_rev"] == "rek.proto/1"


def test_private_permissions(final):
    private, _, _ = final
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    for f in private.iterdir():
        assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_fresh_entropy_each_final(tmp_path):
    a = challenge.create_final(tmp_path / "a", tmp_path / "pa")
    b = challenge.create_final(tmp_path / "b", tmp_path / "pb")
    assert a["commitment"] != b["commitment"] and set(a["ids"]).isdisjoint(b["ids"])


def test_commitment_verifies_and_detects_tampering(final):
    private, public, _ = final
    assert judge.verify_task_commitment(private, public)["ok"]
    m = manifest.load_manifest(private)
    tid = next(t for t, e in m["targets"].items() if "epsilon" in e["params"])
    m["targets"][tid]["params"]["epsilon"] *= 1.0000001
    (private / "manifest.json").write_bytes(canonical_json(m))
    res = judge.verify_task_commitment(private, public)
    assert not res["ok"] and "commitment mismatch" in res["problems"]


def test_commitment_detects_salt_and_public_changes(final):
    private, public, _ = final
    forged = dict(public, ids=list(reversed(public["ids"])))
    assert not judge.verify_task_commitment(private, forged)["ok"]
    forged = dict(public, commitment="0" * 64)
    assert not judge.verify_task_commitment(private, forged)["ok"]
    (private / "salt.hex").write_text("00" * 32)
    assert not judge.verify_task_commitment(private, public)["ok"]


def test_one_final_per_private_dir(final):
    private, _, tmp = final
    with pytest.raises(FileExistsError):
        challenge.create_final(private, tmp / "pub2")


def test_dev_is_deterministic_from_seed(tmp_path):
    cases = [{"family": "rms", "params": {"epsilon": 1.3e-5}}, "softmax", "reverse", "affine", "layer"]
    a = challenge.create_dev(tmp_path / "a", tmp_path / "pa", cases, 5)
    b = challenge.create_dev(tmp_path / "b", tmp_path / "pb", cases, 5)
    c = challenge.create_dev(tmp_path / "c", tmp_path / "pc", cases, 6)
    assert a["ids"] == b["ids"] and a["commitment"] == b["commitment"]
    assert a["ids"] != c["ids"] and a["mode"] == "development"
    ma, mb = manifest.load_manifest(tmp_path / "a"), manifest.load_manifest(tmp_path / "b")
    assert ma == mb
    assert 1e-7 <= ma["targets"][next(t for t, e in ma["targets"].items() if e["case_index"] == 4)]["params"]["epsilon"] <= 1e-3


def test_dev_rejects_bad_cases(tmp_path):
    with pytest.raises(ValueError):
        challenge.create_dev(tmp_path / "a", tmp_path / "pa", [{"family": "rms", "params": {"epsilon": 0.5}}], 1)
    with pytest.raises(ValueError):
        challenge.create_dev(tmp_path / "b", tmp_path / "pb", ["nonsense"], 1)

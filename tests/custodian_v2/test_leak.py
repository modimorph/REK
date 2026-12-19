"""Leak tests: public v2 files, contracts and error replies carry no formula, family, seed, salt or secret path; IDs are opaque and error frames uniform."""
import glob
import json
import os
import re

import pytest

import store
import wire
from conftest import CV2, REAL_ROOT, REPO, describe, query

GENERIC_WORDS = ["family", "formula", "seed", "salt", "entropy", "secret", "holdout", "negative", "supported"]


def forbidden_words():
    path = os.path.join(REAL_ROOT, "leak_words.json")
    if os.path.exists(path):
        with open(path) as f:
            return sorted(set(json.load(f)) | set(GENERIC_WORDS))
    return GENERIC_WORDS


FORBIDDEN = forbidden_words()
PUBLIC_BATCH_KEYS = {"schema", "batch", "rev", "prediction_schema", "targets", "count", "worker", "commitment"}


def public_batch_files():
    return [p for p in glob.glob(os.path.join(CV2, "public", "batch_*.json"))]


def test_public_batch_files_are_opaque():
    files = public_batch_files()
    if not files:
        pytest.skip("batches not published yet")
    all_ids = []
    for p in files:
        with open(p) as f:
            data = json.load(f)
        assert set(data) == PUBLIC_BATCH_KEYS
        text = json.dumps({k: v for k, v in data.items() if k not in ("schema", "prediction_schema")}).lower()
        for word in FORBIDDEN:
            assert word not in text, (p, word)
        for tid in data["targets"]:
            assert re.fullmatch(r"[ta][0-9a-f]{12}", tid)
        assert data["targets"] == sorted(data["targets"])
        all_ids += data["targets"]
    assert len(all_ids) == len(set(all_ids))


def test_commitments_file_holds_only_digests():
    p = os.path.join(CV2, "public", "commitments.json")
    if not os.path.exists(p):
        pytest.skip("not published yet")
    with open(p) as f:
        data = json.load(f)
    for v in data["batches"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", v)


def test_secret_values_absent_from_git_tree():
    if not os.path.exists(os.path.join(REAL_ROOT, "batches", "A", "secret.json")):
        pytest.skip("no real secrets")
    needles = []
    for b in ("A", "B"):
        s = store.load_secret(b, REAL_ROOT)
        needles += [s["salt"], s["entropy"]] + [str(t["holdout_seed"]) for t in s["targets"]]
    tracked = []
    for base in (CV2, os.path.join(REPO, "protocols", "v2"), os.path.join(REPO, "tests", "custodian_v2")):
        for dp, _, fs in os.walk(base):
            tracked += [os.path.join(dp, f) for f in fs if not f.endswith(".pyc")]
    for path in tracked:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8", "ignore")
        for n in needles:
            assert n not in text, path


def test_secret_root_outside_git_and_private():
    if not os.path.isdir(REAL_ROOT):
        pytest.skip("no real secrets")
    assert not REAL_ROOT.startswith(os.path.realpath(REPO))
    assert oct(os.stat(REAL_ROOT).st_mode & 0o777) == "0o700"
    assert not os.path.exists(os.path.join(REAL_ROOT, ".git"))


def test_describe_contract_has_no_family(fresh_root, client_factory):
    c = client_factory(fresh_root)
    h, _ = c.call({"rev": wire.REV, "op": "list", "request_id": "l", "byte_count": 0})
    for tid in h["targets"]:
        d = describe(c, tid)
        assert set(d) == {"rev", "status", "request_id", "contract", "byte_count"}
        assert set(d["contract"]) == {"inputs", "outputs", "dtype", "rows", "width", "abs_bound", "budget"}
        text = json.dumps(d).lower()
        for word in FORBIDDEN:
            assert word not in text, word


def test_error_frames_are_uniform(fresh_root, client_factory):
    c = client_factory(fresh_root)
    h, _ = c.call({"rev": wire.REV, "op": "list", "request_id": "l", "byte_count": 0})
    tid = h["targets"][0]
    frames = []
    bad_requests = [
        query("t" + "f" * 12, ["x"], rid="same"),
        query(tid, ["x", "x"], rid="same"),
        ({"rev": "rek.proto/1", "op": "list", "request_id": "same", "byte_count": 0}, b""),
        ({"rev": wire.REV, "op": "nope", "request_id": "same", "byte_count": 0}, b""),
        ({"rev": wire.REV, "op": "describe", "request_id": "same", "target_id": "/etc/passwd", "byte_count": 0}, b""),
    ]
    for hdr, payload in bad_requests:
        c.send(hdr, payload)
        hb, _, body = c.recv_raw()
        frames.append((hb, body))
    assert len(set(frames)) == 1
    hb = frames[0][0]
    assert json.loads(hb) == {"byte_count": 0, "error": "rejected", "request_id": "same", "rev": wire.REV, "status": "error"}


def test_dev_reveal_disjoint_from_sealed_batches():
    p = os.path.join(CV2, "public", "dev_reveal.json")
    if not os.path.exists(p):
        pytest.skip("not published yet")
    with open(p) as f:
        dev = json.load(f)
    sealed = set()
    for b in ("A", "B"):
        with open(os.path.join(CV2, "public", f"batch_{b}.json")) as f:
            sealed |= set(json.load(f)["targets"])
    assert not sealed & {t["target_id"] for t in dev["targets"]}
    if os.path.exists(os.path.join(REAL_ROOT, "batches", "A", "secret.json")):
        names = {t.get("fn") for b in ("A", "B") for t in store.load_secret(b, REAL_ROOT)["targets"]}
        revealed = {t.get("behaviour") for t in dev["targets"]} - {None}
        assert revealed and not (names - {None}) & revealed

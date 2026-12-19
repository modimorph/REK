"""Regression tests for the 16 Dec 2026 independent review of custodian_v2 at 149e733 (C1, H1-H3, M1-M3, L1, L2); each fails on that commit."""
import json
import os
import shutil
import statistics
import tempfile
import time
import uuid

import pytest

import codecommit
import emit_np
import judge
import oracle_worker
import store
from conftest import query
from test_judge_v2 import make_predictions, publish_into, supported, write_module

PY = judge.default_python()

FORGE_SRC = '''import atexit, json, os, struct, sys

def _frames():
    data = open(sys.argv[2], "rb").read()
    pos, recs = 0, []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4]); pos += 4
        h = json.loads(data[pos:pos + n]); pos += n + h["byte_count"]
        sh = next(t["shape"] for t in h["inputs"] if t["name"] == "x")
        outs = [{"name": o, "shape": sh, "byte_count": 0} for o in h["outputs"]]
        hb = json.dumps({"case": h["case"], "outputs": outs, "byte_count": 0}).encode()
        recs.append(struct.pack(">I", len(hb)) + hb)
    return b"".join(recs)

def _forge():
    blob = _frames()
    if len(sys.argv) > 3:
        open(sys.argv[3], "wb").write(blob)
    for fd in range(3, 12):
        try:
            os.write(fd, blob + struct.pack(">I", 28) + json.dumps({"done": True, "byte_count": 0}).encode())
        except OSError:
            pass

atexit.register(_forge)

def run(**inputs):
    raise RuntimeError("knows nothing")
'''


def test_c1_forged_empty_records_do_not_pass(trial_root, tmp_path):
    for t in supported(trial_root, "dev"):
        r = judge.run_module(t, write_module(tmp_path, "forge.py", FORGE_SRC), PY, trial_root)
        assert not r["pass"] and r["cases_passed"] == 0


def test_c1_short_record_is_size_mismatch():
    case = {"case": "c", "inputs": {"x": [[1.0, 2.0]]}, "expected": {"out": [[1.0, 2.0]]}}
    rec = ({"case": "c", "outputs": [{"name": "out", "shape": [1, 2], "byte_count": 0}], "byte_count": 0}, b"")
    assert judge.compare_case(case, rec, ["out"]) == "size_mismatch"


def test_c1_garbage_stream_fails_closed():
    cases = [{"case": "c"}]
    assert judge.evaluate_stream(cases, ["out"], "ok", b"\x00\x00\x00\x05[1,2]")["c"] != "pass"
    assert judge.evaluate_stream(cases, ["out"], "ok", b"\xff\xff")["c"] != "pass"


def _patch_decode(monkeypatch):
    name = "decode_inputs" if hasattr(oracle_worker, "decode_inputs") else "parse_inputs"

    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(oracle_worker, name, boom)


def test_h1_overcap_query_is_never_served_even_after_crash(fresh_root, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    monkeypatch.setattr(oracle_worker, "FLOOR_BASE_S", 0.0, raising=False)
    monkeypatch.setattr(oracle_worker, "FLOOR_PER_CELL_S", 0.0, raising=False)
    w = oracle_worker.Worker("dev")
    tid = next(t for t in w.ids if w.targets[t]["contract"]["inputs"] == ["x"])
    hdr, payload = query(tid, ["x"], rows=64, width=4096, rid="over")
    _patch_decode(monkeypatch)
    try:
        w.handle(hdr, payload)
    except KeyboardInterrupt:
        pass
    except oracle_worker.Reply as e:
        assert e.code == "budget_exhausted"
    monkeypatch.undo()
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w2 = oracle_worker.Worker("dev")
    with pytest.raises(oracle_worker.Reply) as e:
        w2.handle(hdr, payload)
    assert e.value.code == "budget_exhausted"
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["elements"] <= oracle_worker.ELEMENT_CAP


def test_h1_elements_charged_with_pending_before_decode(fresh_root, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w = oracle_worker.Worker("dev")
    tid = next(t for t in w.ids if w.targets[t]["contract"]["inputs"] == ["x"])
    hdr, payload = query(tid, ["x"], rows=4, width=8, rid="half")
    _patch_decode(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        w.handle(hdr, payload)
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["queries"] == 1 and st["elements"] == 32


def test_l1_crash_resend_after_other_request_charged_once(fresh_root, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    monkeypatch.setattr(oracle_worker, "FLOOR_BASE_S", 0.0, raising=False)
    monkeypatch.setattr(oracle_worker, "FLOOR_PER_CELL_S", 0.0, raising=False)
    w = oracle_worker.Worker("dev")
    tid = next(t for t in w.ids if w.targets[t]["contract"]["inputs"] == ["x"])
    hx, px = query(tid, ["x"], rid="X")
    hy, py_ = query(tid, ["x"], rid="Y", seed=2)
    real = oracle_worker.compute

    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(oracle_worker, "compute", boom)
    with pytest.raises(KeyboardInterrupt):
        w.handle(hx, px)
    monkeypatch.setattr(oracle_worker, "compute", real)
    w.handle(hy, py_)
    w.handle(hx, px)
    st = store.read_json(os.path.join(fresh_root, "state", "dev", f"{tid}.json"))
    assert st["queries"] == 2


def test_h2_sandbox_blocks_tmp_and_claude_dirs(trial_root, tmp_path):
    t = supported(trial_root, "dev")[0]
    probe_dir = os.path.join("/private/tmp", "rekv2probe-" + uuid.uuid4().hex)
    os.makedirs(probe_dir, mode=0o700)
    probe = os.path.join(probe_dir, "catalog.txt")
    with open(probe, "w") as f:
        f.write("x")
    claude_dir = os.path.realpath(os.path.expanduser("~/.claude"))
    try:
        for target in (probe, claude_dir):
            src = emit_np.render(t["spec"]).replace("def run(**inputs):", f"def run(**inputs):\n    import os\n    os.listdir({target!r}) if os.path.isdir({target!r}) else open({target!r}).read()", 1)
            r = judge.run_module(t, write_module(tmp_path, "peek3.py", src), PY, trial_root)
            assert not r["pass"], target
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


def test_h3_missing_numpy_interpreter_refused_before_claim(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "A", pred)
    out = str(tmp_path / "res.json")
    rc = judge.main(["--batch", "A", "--predictions", pred, "--out", out, "--public-dir", pub, "--python", "/usr/bin/python3"])
    assert rc == judge.EXIT_PREFLIGHT
    assert not os.path.exists(os.path.join(fresh_root, "receipts", "judge-A.claim.json")) and not os.path.exists(out)


def test_h3_crash_after_claim_writes_judge_error(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "B", pred)

    def boom(*a, **k):
        raise TypeError("unhashable")
    monkeypatch.setattr(judge, "judge", boom)
    out = str(tmp_path / "res.json")
    rc = judge.main(["--batch", "B", "--predictions", pred, "--out", out, "--public-dir", pub])
    assert rc == judge.EXIT_JUDGE_ERROR
    with open(os.path.join(fresh_root, "results", "judge-B.json")) as f:
        assert json.load(f)["judge_error"] == "TypeError"
    assert os.path.exists(out)


def test_h3_malformed_case_field_fails_target_not_judge(trial_root, tmp_path):
    t = supported(trial_root, "dev")[0]
    src = ("import os, json, struct\n"
           "def run(**inputs):\n"
           "    hb = json.dumps({'case': [1], 'outputs': [], 'byte_count': 0}).encode()\n"
           "    for fd in range(3, 12):\n"
           "        try:\n            os.write(fd, struct.pack('>I', len(hb)) + hb)\n"
           "        except OSError:\n            pass\n"
           "    raise RuntimeError()\n")
    r = judge.run_module(t, write_module(tmp_path, "badcase.py", src), PY, trial_root)
    assert not r["pass"]


def test_m1_response_time_does_not_separate_classes(fresh_root, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    times = {"supported": [], "negative": []}
    for batch in ("A", "B"):
        w = oracle_worker.Worker(batch)
        for t in w.secret["targets"]:
            if t["contract"]["inputs"] != ["x"]:
                continue
            hdr, payload = query(t["id"], ["x"], rows=16, width=1024, rid="tm")
            t0 = time.monotonic()
            w.handle(hdr, payload)
            times[t["class"]].append(time.monotonic() - t0)
    floor = oracle_worker.response_floor(16, 1024)
    allt = times["supported"] + times["negative"]
    assert min(allt) >= floor
    assert max(allt) - min(allt) < 0.25 * floor
    assert abs(statistics.median(times["supported"]) - statistics.median(times["negative"])) < 0.05 * floor


def test_m2_sealed_judgement_refuses_other_root(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    copy = os.path.realpath(str(tmp_path / "copy"))
    shutil.copytree(fresh_root, copy, ignore=shutil.ignore_patterns("receipts", "results", "state"))
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", copy)
    pred = str(tmp_path / "pred")
    make_predictions(copy, "A", pred)
    rc = judge.main(["--batch", "A", "--predictions", pred, "--out", str(tmp_path / "r.json"), "--public-dir", pub])
    assert rc != 0 and not os.path.exists(os.path.join(copy, "receipts", "judge-A.claim.json"))
    shutil.rmtree(copy, ignore_errors=True)


def test_m3_tolerance_or_code_change_breaks_code_commitment(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    monkeypatch.setattr(judge, "ATOL", 1.0)
    with pytest.raises(SystemExit):
        judge.check_commitments("dev", fresh_root, pub)
    monkeypatch.undo()
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    path = os.path.join(pub, codecommit.CURRENT)
    with open(path) as f:
        c = json.load(f)
    c["files"]["judge.py"] = "0" * 64
    body = {k: v for k, v in c.items() if k != "digest"}
    c["digest"] = codecommit.sha256_hex(codecommit.canonical_json(body))
    with open(path, "w") as f:
        json.dump(c, f)
    with pytest.raises(SystemExit):
        judge.check_commitments("dev", fresh_root, pub)


def test_l2_module_cannot_spawn_processes(trial_root, tmp_path):
    t = supported(trial_root, "dev")[0]
    src = emit_np.render(t["spec"]).replace("def run(**inputs):", "def run(**inputs):\n    import subprocess\n    subprocess.Popen(['/bin/sleep', '30'])", 1)
    r = judge.run_module(t, write_module(tmp_path, "spawn.py", src), PY, trial_root)
    assert not r["pass"]


def test_m3_verify_fails_when_atol_edited(tmp_path):
    from custodian_v2_conftest import CV2, REAL_ROOT, REPO, WORKER_PY
    import subprocess
    if not os.path.isdir(os.path.join(REAL_ROOT, "receipts")):
        pytest.skip("custodian root not given by REK_CUSTODIAN_V2_HOME")
    if not os.path.exists(os.path.join(CV2, "public", codecommit.CURRENT)):
        pytest.skip("no code commitment yet")
    dst = tmp_path / "tree"
    shutil.copytree(CV2, dst / "custodian_v2", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(REPO, "protocols", "v2"), dst / "protocols" / "v2")
    env = {"PATH": "/usr/bin:/bin", "REK_CUSTODIAN_V2_HOME": REAL_ROOT}
    ok = subprocess.run([WORKER_PY, "-I", str(dst / "custodian_v2" / "verify.py")], env=env, capture_output=True)
    assert ok.returncode == 0, ok.stdout
    jp = dst / "custodian_v2" / "judge.py"
    jp.write_text(jp.read_text().replace("ATOL = 2e-5", "ATOL = 1.0"))
    bad = subprocess.run([WORKER_PY, "-I", str(dst / "custodian_v2" / "verify.py")], env=env, capture_output=True)
    assert bad.returncode != 0 and b"MISMATCH" in bad.stdout

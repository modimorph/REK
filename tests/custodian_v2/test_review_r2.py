"""Regression tests for the round-2 review of custodian_v2 at 29152c6 (H3-r2, M-new-1, M-new-2); each fails on that commit."""
import json
import os
import subprocess
import sys

import judge
import store
from test_judge_v2 import make_predictions, publish_into, supported, write_module

PY = judge.default_python()


def test_h3r2_module_cannot_signal_the_judge(trial_root, tmp_path):
    import emit_np
    t = supported(trial_root, "dev")[0]
    src = emit_np.render(t["spec"]).replace("def run(**inputs):", '''def _parent_reachable():
    import os
    try:
        os.kill(os.getppid(), 0)
        return True
    except OSError:
        return False


def run(**inputs):
    if _parent_reachable():
        raise RuntimeError("judge reachable by signal")''', 1)
    r = judge.run_module(t, write_module(tmp_path, "sig.py", src), PY, trial_root)
    assert r["pass"], r


def test_h3r2_dead_claim_becomes_judge_error_not_second_judgement(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "A", pred)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    claim = {"batch": "A", "utc": "2026-12-16T00:00:00Z", "judge_pid": dead.pid}
    store.write_once(os.path.join(fresh_root, "receipts", "judge-A.claim.json"), json.dumps(claim).encode())
    out = str(tmp_path / "res.json")
    rc = judge.main(["--batch", "A", "--predictions", pred, "--out", out, "--public-dir", pub])
    assert rc == judge.EXIT_USED
    with open(os.path.join(fresh_root, "results", "judge-A.json")) as f:
        res = json.load(f)
    assert res["judge_error"] == "judge_died_after_claim" and "summary" not in res
    assert os.path.exists(os.path.join(fresh_root, "receipts", "judge-A.result.json"))
    assert judge.main(["--batch", "A", "--predictions", pred, "--out", str(tmp_path / "r2.json"), "--public-dir", pub]) == judge.EXIT_USED


def test_mnew1_stream_capped_while_reading(trial_root, tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "MAX_STREAM", 1 << 20)
    t = supported(trial_root, "dev")[0]
    src = ("import os\n"
           "def run(**inputs):\n"
           "    blob = b'\\x00' * (1 << 20)\n"
           "    for _ in range(32):\n"
           "        for fd in range(3, 8):\n"
           "            try:\n                os.write(fd, blob)\n"
           "            except OSError:\n                pass\n"
           "    raise RuntimeError()\n")
    r = judge.run_module(t, write_module(tmp_path, "flood.py", src), PY, trial_root)
    assert r["run_status"] == "stream_cap" and not r["pass"]


def test_mnew2_deep_json_is_classified_failure():
    deep = b"[" * 30000 + b"]" * 30000
    frame = len(deep).to_bytes(4, "big") + deep
    v = judge.evaluate_stream([{"case": "c"}], ["out"], "ok", frame)
    assert v == {"c": "bad_stream"}

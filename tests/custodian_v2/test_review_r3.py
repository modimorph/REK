"""Regression tests for the round-3 review of custodian_v2 at b868eca: reused judge PID, orphan cleanup after a dead judge, and response-time jitter."""
import json
import os
import subprocess
import sys
import tempfile
import time

import judge
import oracle_worker
import store
from test_judge_v2 import make_predictions, publish_into


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_reused_pid_with_other_start_time_is_dead(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "A", pred)
    claim = {"batch": "A", "utc": "2026-12-16T00:00:00Z", "judge_pid": os.getpid(), "judge_start": "Thu Jan  1 00:00:00 1970"}
    store.write_once(os.path.join(fresh_root, "receipts", "judge-A.claim.json"), json.dumps(claim).encode())
    rc = judge.main(["--batch", "A", "--predictions", pred, "--out", str(tmp_path / "r.json"), "--public-dir", pub])
    assert rc == judge.EXIT_USED
    with open(os.path.join(fresh_root, "results", "judge-A.json")) as f:
        assert json.load(f)["judge_error"] == "judge_died_after_claim"


def test_dead_judge_orphans_killed_and_workdirs_removed(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "B", pred)
    orphan = subprocess.Popen(["/bin/sleep", "120"], start_new_session=True)
    work = os.path.realpath(tempfile.mkdtemp(prefix="rekv2judge-"))
    with open(os.path.join(work, "cases.bin"), "wb") as f:
        f.write(b"holdout")
    rdir = os.path.join(fresh_root, "receipts")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "judge-B.children.jsonl"), "w") as f:
        f.write(json.dumps({"workdir": work}) + "\n")
        f.write(json.dumps({"pid": orphan.pid, "start": judge.process_start(orphan.pid)}) + "\n")
    claim = {"batch": "B", "utc": "2026-12-16T00:00:00Z", "judge_pid": _dead_pid(), "judge_start": "x"}
    store.write_once(os.path.join(rdir, "judge-B.claim.json"), json.dumps(claim).encode())
    try:
        rc = judge.main(["--batch", "B", "--predictions", pred, "--out", str(tmp_path / "r.json"), "--public-dir", pub])
        assert rc == judge.EXIT_USED
        deadline = time.time() + 5
        while orphan.poll() is None and time.time() < deadline:
            time.sleep(0.05)
        assert orphan.poll() is not None
        assert not os.path.exists(work)
        with open(os.path.join(fresh_root, "results", "judge-B.json")) as f:
            res = json.load(f)
        assert res["orphans_killed"] == 1 and res["workdirs_removed"] == 1
    finally:
        if orphan.poll() is None:
            orphan.kill()


def test_live_judge_tracks_children(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "A", pred)
    assert judge.main(["--batch", "A", "--predictions", pred, "--out", str(tmp_path / "r.json"), "--public-dir", pub]) == 0
    with open(os.path.join(fresh_root, "receipts", "judge-A.children.jsonl")) as f:
        recs = [json.loads(ln) for ln in f]
    assert any("pid" in r and r["start"] for r in recs) and any("workdir" in r for r in recs)
    with open(os.path.join(fresh_root, "receipts", "judge-A.claim.json")) as f:
        assert json.load(f)["judge_start"]


def test_floor_wait_overshoot_is_small():
    over = []
    for _ in range(20):
        t0 = time.monotonic()
        oracle_worker.wait_until(t0 + 0.03)
        over.append(time.monotonic() - t0 - 0.03)
    assert max(over) < 0.003

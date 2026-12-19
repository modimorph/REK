"""Resume test: a discover process killed after its first decision resumes without redeciding targets or consuming extra oracle budget."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))

import e2e_helpers as H  # noqa: E402

CASES = [
    {"family": "rms", "params": {"epsilon": 3.7e-6}},
    {"family": "layer", "params": {"epsilon": 2.3e-6}},
    {"family": "l2", "params": {"epsilon": 6.0e-6}},
    {"family": "softmax"},
]


@pytest.fixture
def rid():
    r = H.new_run_id()
    yield r
    H.cleanup(r)


def spawn_discover(rid):
    return subprocess.Popen(
        [H.PY, "-m", "rek", "discover", "--run", f"runs/{rid}"],
        cwd=H.ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
    )


def decision_files(run):
    return sorted((run / "decisions").glob("*.json"))


def test_discover_killed_after_first_decision_resumes_exactly_once(rid):
    run = H.staged_run(rid, CASES, upto="freeze")
    ids = H.read(run / "challenge.json")["ids"]
    assert len(ids) == 4

    proc = spawn_discover(rid)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not decision_files(run):
        time.sleep(0.002)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    at_kill = len(decision_files(run))
    assert at_kill >= 1
    if at_kill == 4:
        pytest.skip("discover finished before SIGKILL landed")

    time.sleep(0.2)
    first_decided = {p.stem: p.read_bytes() for p in decision_files(run)}

    code, out = H.rek("discover", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"], out

    final = decision_files(run)
    assert sorted(p.stem for p in final) == sorted(ids)
    for p in final:
        if p.stem in first_decided:
            assert p.read_bytes() == first_decided[p.stem]
    decisions = {p.stem: json.loads(p.read_text()) for p in final}
    assert all(d["status"] != "internal_error" for d in decisions.values())

    decide_events = [e for e in H.events(run) if e["event_type"] == "decision"]
    per_target = {}
    for e in decide_events:
        per_target[e["subject"]] = per_target.get(e["subject"], 0) + 1
    assert per_target == {t: 1 for t in ids}

    counters = json.loads((H.private_path(rid) / "worker" / "counters.json").read_text())
    for tid in ids:
        reported = decisions[tid]["budget_used"]["queries"]
        assert counters[tid]["attempts"] == reported, (tid, counters[tid], reported)
        assert counters[tid]["elements"] == decisions[tid]["budget_used"]["elements"]


def test_discover_records_decision_written_but_not_logged_before_kill(rid):
    run = H.staged_run(rid, CASES, upto="freeze")
    ids = H.read(run / "challenge.json")["ids"]
    code, out = H.rek("discover", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"], out
    events_path = run / "events.jsonl"
    lines = events_path.read_text().splitlines()
    assert json.loads(lines[-1])["event_type"] == "decision"
    lost = json.loads(lines[-1])["subject"]
    events_path.write_text("\n".join(lines[:-1]) + "\n")

    code, out = H.rek("discover", "--run", f"runs/{rid}")
    assert code == 0 and out["ok"], out

    decide_events = [e for e in H.events(run) if e["event_type"] == "decision"]
    per_target = {}
    for e in decide_events:
        per_target[e["subject"]] = per_target.get(e["subject"], 0) + 1
    assert per_target == {t: 1 for t in ids}
    recovered = [e for e in decide_events if e["subject"] == lost]
    assert recovered[0]["extra"]["recovered"] is True

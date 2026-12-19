"""Regression tests for interpreter resolution in the custodian_v2 judge (AMENDMENT-4): no local path in code or results."""
import json
import os
import re
import subprocess
import sys

import judge
from test_judge_v2 import make_predictions, publish_into

HERE = os.path.dirname(os.path.abspath(__file__))
PRIVATE = re.compile("|".join(["ssh" + " pc", "~/" + "ft/", "/" + "Users" + "/", r"100\.\d+\.\d+\.\d+"]))


def test_custodian_sources_hold_no_local_path():
    base = os.path.realpath(os.path.join(HERE, "..", ".."))
    names = subprocess.run(["git", "ls-files", "-z", "custodian_v2", "protocols/v2", "tests/custodian_v2"], cwd=base,
                           capture_output=True, check=True).stdout.decode().split("\0")
    hits = []
    for name in filter(None, names):
        with open(os.path.join(base, name), encoding="utf-8", errors="ignore") as f:
            hits += [f"{name}: {m.group(0)}" for m in PRIVATE.finditer(f.read())]
    assert hits == []


def test_interpreter_resolution_order(monkeypatch):
    monkeypatch.delenv("REK_JUDGE_PYTHON", raising=False)
    assert judge.resolve_python() == (sys.executable, "judge_process")
    monkeypatch.setenv("REK_JUDGE_PYTHON", "/opt/py/bin/python3")
    assert judge.resolve_python() == ("/opt/py/bin/python3", "env")
    assert judge.resolve_python("/x/python") == ("/x/python", "flag")


def test_result_records_interpreter_without_path(fresh_root, tmp_path, monkeypatch):
    monkeypatch.delenv("REK_JUDGE_PYTHON", raising=False)
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "dev", pred)
    out = str(tmp_path / "r.json")
    assert judge.main(["--batch", "dev", "--predictions", pred, "--out", out, "--public-dir", pub]) == 0
    with open(out) as f:
        text = f.read()
    interp = json.loads(text)["claim"]["interpreter"]
    assert interp["source"] == "judge_process" and interp["numpy"]
    assert sys.executable not in text and os.path.realpath(sys.executable) not in text


def test_interpreter_without_numpy_fails_canary(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "dev", pred)
    monkeypatch.setenv("REK_JUDGE_PYTHON", "/usr/bin/python3")
    rc = judge.main(["--batch", "dev", "--predictions", pred, "--out", str(tmp_path / "r.json"), "--public-dir", pub])
    assert rc == judge.EXIT_PREFLIGHT

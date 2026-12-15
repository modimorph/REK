"""Resilience tests: a writer killed mid-record leaves a recoverable log, and atomic writes never expose partial files."""
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from rek import contracts as C
from rek.evidence.store import RunStore, read_jsonl

SRC = os.path.join(os.path.dirname(__file__), "..", "..", "src")


def test_partial_trailing_record_is_repaired_with_diagnostic(tmp_path):
    run = tmp_path / "runs" / "res"
    with RunStore(run) as st:
        st.event("a")
        st.event("b")
    with open(run / "events.jsonl", "ab") as f:
        f.write(b'{"schema":"rek.event/1","seq":2,"trunc')
    with pytest.raises(C.IntegrityError):
        read_jsonl(run / "events.jsonl")
    with RunStore(run) as st:
        assert len(st.events()) == 2
        st.event("c")
        assert st.verify_chain()["ok"]
    assert list(run.glob("events.jsonl.partial.*"))


def test_corrupt_middle_record_is_integrity_error(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a":1}\n{bad\n{"a":2}\n')
    with pytest.raises(C.IntegrityError):
        read_jsonl(p, repair=True)


def test_killed_writer_subprocess_leaves_consistent_chain(tmp_path):
    run = tmp_path / "runs" / "kill"
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {SRC!r})
        from rek.evidence.store import RunStore
        st = RunStore(sys.argv[1]).lock()
        i = 0
        while True:
            st.event("tick", subject=str(i)); i += 1
            st.put_artifact(("x" * 50000 + str(i)).encode(), "blob.txt")
    """)
    p = subprocess.Popen([sys.executable, "-c", code, str(run)])
    time.sleep(1.0)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    with RunStore(run) as st:
        n = len(st.events())
        assert n > 0
        st.event("resumed")
        assert st.verify_chain()["ok"]
    for blob in run.glob("artifacts/*/blob.txt"):
        assert C.sha256_hex(blob.read_bytes()) == blob.parent.name

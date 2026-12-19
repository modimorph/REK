"""Batch robustness regressions from the 4a62343 review: protocol faults, internal errors and nonfinite comparison never stop solve_all."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rek.v2 import ir as IR
from rek.v2 import solve as SV
from rek.v2.search import norm_err

HERE = Path(__file__).resolve().parent
BAD, GOOD = "neg-position", "neg-cross-row"


def _run(tmp_path, mode, **kw):
    out = tmp_path / "pred"
    s = SV.solve_all([sys.executable, str(HERE / "fault_worker.py"), mode, BAD], out, targets=[BAD, GOOD], **kw)
    ev = json.loads((Path(str(out) + "-evidence") / "summary.json").read_text())
    assert ev["targets"] == 2 and (out / f"{BAD}.json").exists() and (out / f"{GOOD}.json").exists()
    return {r["target_id"]: r for r in s["per_target"]}, s


@pytest.mark.parametrize("mode", ["describe_reject", "crash", "hang"])
def test_protocol_fault_isolated_to_one_target(tmp_path, mode):
    per, s = _run(tmp_path, mode, timeout=3.0)
    assert per[BAD]["status"] == "abstained"
    assert per[GOOD]["reason"] not in ("invalid_response", "internal_error", "describe_rejected")
    if mode != "describe_reject":
        assert s["worker_restarts"] >= 1


def test_internal_error_becomes_abstention(tmp_path, monkeypatch):
    real = SV._run

    def boom(sess, plan, obs, caps):
        if sess.tid == BAD:
            raise IR.IRError("too deep")
        return real(sess, plan, obs, caps)

    monkeypatch.setattr(SV, "_run", boom)
    per, _ = _run(tmp_path, "none")
    assert per[BAD]["reason"] == "internal_error"
    assert per[GOOD]["status"] == "abstained" and per[GOOD]["reason"] != "internal_error"


def test_norm_err_distinguishes_nonfinite_kinds():
    one = np.array([1.0])
    assert norm_err(np.array([np.inf, 1.0]), np.array([-np.inf, 1.0])) == np.inf
    assert norm_err(np.array([np.nan, 1.0]), np.array([np.inf, 1.0])) == np.inf
    assert norm_err(np.array([np.inf, 1.0]), np.array([np.inf, 1.0])) == 0.0
    assert norm_err(one, one) == 0.0


def test_confirmation_plan_is_seeded_wide_and_large():
    a = SV.confirm_plan(("x", "w"), 1)
    b = SV.confirm_plan(("x", "w"), 2)
    assert not np.array_equal(a[0]["x"], b[0]["x"])
    widths = {d["x"].shape[1] for d in a}
    assert {1, 4093, 4096}.issubset(widths) and max(float(np.max(np.abs(d["x"]))) for d in a) >= 4000.0
    assert sum(sum(v.size for v in d.values()) for d in SV.confirm_plan(("x", "r", "w", "b"), 1)) <= 131072 - 12000

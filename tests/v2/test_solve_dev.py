"""End-to-end v2 discovery on the public dev oracle via the CLI: positives recovered within budget, out-of-grammar negatives abstain, rek.pred/2 files are well formed and their CPU modules match an independent float64 reference."""
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rek.contracts import compare
from rek.v2.dev_oracle import DEV_EDGE, DEV_NEGATIVE, DEV_POSITIVE, contract_of, reference
from rek.v2.solve import design

from v2util import ORACLE_CMD, run_module_fresh

EXPECTED_TEXT = {
    "dev-fused-add-rms-w": "residual=add(r,x)",
    "dev-fused-add-rms-wb": "add(b,",
    "dev-fused-add-rms-gemma": "add(1.0,w)",
    "dev-rms-outside-w": "div(x,add(",
    "dev-layernorm-wb": "sub(x,mean(x))",
    "dev-softmax": "sum(exp(",
    "dev-silu-w": "sigmoid(x)",
    "dev-tanh-affine": "tanh(mul(w,x))",
    "dev-maxabs-norm": "max(abs(x))",
    "dev-gelu-residual": "erf(",
    "dev-l2-inside": "sum(square(x))",
    "dev-gauss-scaled": "exp(mul(-0.37",
    "dev-x-sigmoid-scaled": "sigmoid(mul(1.37",
    "dev-tanh-scaled-wb": "tanh(mul(0.61",
    "dev-gelu-tanh": "tanh(",
}
TRUE_EPS = {"dev-fused-add-rms-w": 1e-5, "dev-fused-add-rms-wb": 3.7e-6, "dev-fused-add-rms-gemma": 1e-6, "dev-rms-outside-w": 2.5e-4, "dev-layernorm-wb": 1e-5, "dev-maxabs-norm": 1e-3, "dev-l2-inside": 1e-6, "dev-rms-big-eps": 0.2, "dev-rms-tiny-eps": 1e-12}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2dev")
    cmd = [sys.executable, "-m", "rek", "v2-solve", "--worker-cmd", shlex.join(ORACLE_CMD), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    return out


def _preds(run_dir):
    out = {}
    ev_dir = Path(str(run_dir) + "-evidence")
    for f in run_dir.glob("*.json"):
        d = json.loads(f.read_text())
        ev = json.loads((ev_dir / (f.stem + ".evidence.json")).read_text())
        out[d["target_id"]] = (d, ev)
    return out


def test_pred_schema(run_dir):
    preds = _preds(run_dir)
    assert set(preds) == set(DEV_POSITIVE + DEV_NEGATIVE + DEV_EDGE)
    for d, _ in preds.values():
        assert set(d) == {"target_id", "status", "expression", "cpu_module", "queries_used"}
        assert d["status"] in ("identified", "abstained")
        assert 1 <= d["queries_used"] <= 24
        assert (d["cpu_module"] is None) == (d["status"] == "abstained")
    assert sorted(p.name for p in run_dir.iterdir()) == sorted([f"{t}.json" for t in preds] + [d["cpu_module"] for d, _ in preds.values() if d["cpu_module"]])
    s = json.loads((Path(str(run_dir) + "-evidence") / "summary.json").read_text())
    assert s["targets"] == len(DEV_POSITIVE + DEV_NEGATIVE + DEV_EDGE)


@pytest.mark.parametrize("tid", DEV_POSITIVE)
def test_positive_identified_within_budget(run_dir, tid):
    d, ev = _preds(run_dir)[tid]
    assert d["status"] == "identified", ev.get("reason")
    assert EXPECTED_TEXT.get(tid, "") in d["expression"]
    assert ev["elements_used"] <= 131072 and ev["solver_seconds"] < 60.0
    if tid in TRUE_EPS:
        lo, hi = (float(t) for t in ev["eps_interval"])
        assert lo < hi
        assert lo <= TRUE_EPS[tid] * 1.01 and hi >= TRUE_EPS[tid] * 0.99


@pytest.mark.parametrize("tid", DEV_NEGATIVE)
def test_negative_abstains(run_dir, tid):
    d, ev = _preds(run_dir)[tid]
    assert d["status"] == "abstained" and d["expression"] is None
    assert ev["reason"] in ("no_in_grammar_fit", "cross_row_dependence", "nondeterministic", "confirmation_failed", "no_in_grammar_fit_after_active")


def test_edge_target_does_not_crash_batch(run_dir):
    d, ev = _preds(run_dir)["edge-gelu-tanh-res-wb"]
    assert d["status"] in ("identified", "abstained")
    if d["status"] == "abstained":
        assert ev["reason"] != "internal_error"


def test_confirmation_seed_is_recorded_and_probes_are_wide(run_dir):
    for d, ev in _preds(run_dir).values():
        if d["status"] == "identified":
            assert isinstance(ev["confirm_seed"], int)
            shapes = [q.get("shape") for q in ev["query_log"] if q["tag"].startswith("confirm")]
            assert [8, 1] in shapes and [2, 4096] in shapes and [4, 2048] in shapes and [3, 4093] in shapes and [4, 1531] in shapes
            env = ev["probed_envelope"]
            assert env["max_non_power_of_two_width"] == 4093 and env["max_abs_x"] >= 4000.0 and env["outlier_rows"] >= 3
            assert ev["elements_used"] <= 131072


def test_cross_row_and_nondeterminism_have_counterexamples(run_dir):
    preds = _preds(run_dir)
    assert preds["neg-cross-row"][1]["reason"] == "cross_row_dependence"
    assert preds["neg-nondeterministic"][1]["reason"] == "nondeterministic"
    for t in ("neg-cross-row", "neg-nondeterministic"):
        assert preds[t][1]["counterexample"]["detail"]["norm_error"] > 1.0


@pytest.mark.parametrize("tid", DEV_POSITIVE)
def test_cpu_module_matches_independent_reference(run_dir, tid):
    d, _ = _preds(run_dir)[tid]
    src = (run_dir / d["cpu_module"]).read_bytes()
    names, _ = contract_of(tid)
    for seed, (rows, width) in enumerate([(1, 1), (9, 7), (2, 129), (1, 4096)]):
        inp = design(50 + seed, rows, width, tuple(names))
        inp = {k: inp[k] for k in names}
        got = run_module_fresh(src, inp)
        want = reference(tid, inp)
        for k in want:
            res = compare(want[k], got[k], "cpu")
            assert res["pass"], (tid, rows, width, k, res)

"""Judge tests: CPU module execution in a fresh process, output comparison, seal tamper detection and prediction scoring."""
import json
import shutil

import numpy as np
import pytest

from custodian import holdout, judge
from custodian.manifest import entry
from rek.contracts import canonical_json, make_ir, record_digest, sha256_hex

GOOD_RMS = '''
import numpy as np
EPS = 1.3e-5
def run(x):
    a = x.astype(np.float64)
    return (a / np.sqrt((a * a).mean(axis=1, keepdims=True) + EPS)).astype(np.float32)
'''
WRONG_EPS = GOOD_RMS.replace("1.3e-5", "1.3e-3")
MUTATING = GOOD_RMS.replace("    a = x", "    x[0, 0] = x[0, 0] + 1.0\n    a = x")
CRASHING = "def run(x):\n    raise RuntimeError('boom')\n"
WRONG_DTYPE = GOOD_RMS.replace(".astype(np.float32)", "")
SUBSET = ["w0001_r01_c1", "w0007_r09_c2", "w0033_r09_c6", "w0128_r01_c8", "w0031_r09_c4"]


def run_source(dev, tmp, source):
    p = tmp / "mod.py"
    p.write_text(source)
    return judge.judge_cpu(dev["private"], dev["tid"][0], p, case_ids=SUBSET)


def test_good_module_passes(dev):
    res = run_source(dev, dev["tmp"], GOOD_RMS)
    assert len(res) == len(SUBSET) and all(r["pass"] and r["input_unchanged"] for r in res)


def test_wrong_epsilon_fails_numerically(dev):
    res = run_source(dev, dev["tmp"], WRONG_EPS)
    assert any(not r["pass"] and r["failure_class"] == "numeric_mismatch" for r in res)


def test_mutated_input_is_flagged(dev):
    res = run_source(dev, dev["tmp"], MUTATING)
    assert all(not r["pass"] and r["reason"] == "input_mutated" for r in res)


def test_crash_and_dtype_and_import_failures(dev):
    assert all(r["failure_class"] == "runtime_error" for r in run_source(dev, dev["tmp"], CRASHING))
    assert all(r["reason"] == "dtype_mismatch" for r in run_source(dev, dev["tmp"], WRONG_DTYPE))
    assert all(r["failure_class"] == "runtime_error" for r in run_source(dev, dev["tmp"], "def run(:\n"))


def test_emitted_module_cannot_import_custodian(dev):
    probe = "import importlib.util\ndef run(x):\n    assert importlib.util.find_spec('custodian') is None\n    return x\n"
    res = run_source(dev, dev["tmp"], probe)
    assert all(r.get("reason") != "AssertionError" for r in res)


def test_judge_outputs_missing_unknown_and_pass(dev):
    tid = dev["tid"][0]
    cs = dict(holdout.cases(dev["private"], tid))
    ids = SUBSET[:2]
    outs = {c: holdout.expected(dev["private"], tid, c) for c in ids}
    outs["bogus"] = outs[ids[0]]
    res = {r["case_id"]: r for r in judge.judge_outputs(dev["private"], tid, outs, "gpu")}
    assert len(res) == 192 + 1
    assert all(res[c]["pass"] for c in ids)
    assert res["bogus"]["reason"] == "unknown_case"
    missing = [r for r in res.values() if r.get("reason") == "missing_case"]
    assert len(missing) == 190
    bad = {c: v.copy() for c, v in outs.items() if c != "bogus"}
    bad[ids[0]][0, 0] += 1.0
    r = {x["case_id"]: x for x in judge.judge_outputs(dev["private"], tid, bad, "cpu")}
    assert not r[ids[0]]["pass"] and r[ids[1]]["pass"]
    assert cs


def make_run(tmp, public, bump=None):
    run = tmp / "run"
    (run / "commitments").mkdir(parents=True)
    (run / "decisions").mkdir()
    preds, arts = {}, {}
    for tid in public["ids"]:
        data = canonical_json({"id": tid, "status": "abstained", "solver_hash": "abc"})
        (run / "decisions" / f"{tid}.json").write_bytes(data)
        preds[tid] = sha256_hex(data)
        src = f"# source {tid}\n".encode()
        d = sha256_hex(src)
        (run / "artifacts" / d).mkdir(parents=True, exist_ok=True)
        (run / "artifacts" / d / "kernel.py").write_bytes(src)
        arts[tid] = {"cpu": d, "gpu": None}
    seal = {"schema": "rek.seal/1", "task_commitment": public["commitment"], "predictions": preds, "artifacts": arts, "solver_hash": "abc"}
    seal["digest"] = record_digest("rek.seal", seal)
    (run / "commitments" / "seal.json").write_bytes(canonical_json(seal))
    return run, seal


def test_seal_verifies_when_intact(dev):
    run, _ = make_run(dev["tmp"], dev["public"])
    res = judge.verify_seal(run, dev["public"])
    assert res["ok"], res


def test_seal_detects_mutated_decision(dev):
    run, _ = make_run(dev["tmp"], dev["public"])
    tid = dev["public"]["ids"][0]
    (run / "decisions" / f"{tid}.json").write_bytes(canonical_json({"id": tid, "status": "identified", "solver_hash": "abc"}))
    res = judge.verify_seal(run)
    assert not res["ok"] and f"decision changed {tid}" in res["problems"]


def test_seal_detects_changed_artifact_missing_decision_and_extra(dev):
    run, seal = make_run(dev["tmp"], dev["public"])
    tid = dev["public"]["ids"][1]
    d = seal["artifacts"][tid]["cpu"]
    (run / "artifacts" / d / "kernel.py").write_bytes(b"tampered")
    res = judge.verify_seal(run)
    assert any("artifact missing or changed" in p for p in res["problems"])
    run2, _ = make_run(dev["tmp"] / "b", dev["public"]) if (dev["tmp"] / "b").mkdir() is None else (None, None)
    (run2 / "decisions" / f"{dev['public']['ids'][2]}.json").unlink()
    (run2 / "decisions" / "extra.json").write_bytes(b"{}")
    problems = judge.verify_seal(run2)["problems"]
    assert any(p.startswith("decision missing") for p in problems) and "unsealed decision extra" in problems


def test_seal_detects_forged_digest_and_missing_seal(dev):
    run, seal = make_run(dev["tmp"], dev["public"])
    tid = dev["public"]["ids"][0]
    forged = dict(seal)
    forged["solver_hash"] = "other"
    (run / "commitments" / "seal.json").write_bytes(canonical_json(forged))
    assert "seal digest mismatch" in judge.verify_seal(run)["problems"]
    shutil.rmtree(run / "commitments")
    assert judge.verify_seal(run) == {"ok": False, "problems": ["seal missing"]}
    assert tid


def test_seal_detects_wrong_task_commitment(dev):
    run, _ = make_run(dev["tmp"], dev["public"])
    other = dict(dev["public"], commitment="1" * 64)
    assert "task commitment differs from challenge" in judge.verify_seal(run, other)["problems"]


def pred(tid, status="identified", family="rms", eps=None, alts=None):
    ir = make_ir(family, eps) if status == "identified" else None
    return {"id": tid, "status": status, "ir_or_null": ir, "rejected_alternatives": alts or []}


def test_score_outcomes(dev):
    p = dev["private"]
    rms_t, layer_t, soft_t, rev_t = dev["tid"][0], dev["tid"][1], dev["tid"][2], dev["tid"][4]
    s = judge.score_target(p, rms_t, pred(rms_t, eps=1.3e-5 * 1.005))
    assert s["outcome"] == "recovered" and s["param_ok"] and s["true_class"] == "supported"
    assert judge.score_target(p, rms_t, pred(rms_t, eps=1.3e-5 * 1.5))["outcome"] == "wrong_parameter"
    assert judge.score_target(p, rms_t, pred(rms_t, family="l2", eps=1.3e-5))["outcome"] == "wrong_family"
    assert judge.score_target(p, soft_t, pred(soft_t, family="softmax"))["outcome"] == "recovered"
    assert judge.score_target(p, rev_t, pred(rev_t, family="softmax"))["outcome"] == "false_accept"
    justified = pred(rev_t, "abstained")
    justified.update({"stop_reason": "no family fits", "residual_summary": {"surviving": []}})
    assert judge.score_target(p, rev_t, justified)["outcome"] == "abstained_correct"
    bare = judge.score_target(p, rev_t, pred(rev_t, "abstained"))
    assert bare["outcome"] == "abstained_unjustified" and not bare["counts_as_rejection"]
    assert judge.score_target(p, layer_t, pred(layer_t, "abstained"))["outcome"] == "abstained_miss"
    two = pred(rev_t, "ambiguous", alts=["x"])
    two["residual_summary"] = {"surviving": ["rms", "l2"]}
    amb = judge.score_target(p, rev_t, two)
    assert amb["outcome"] == "ambiguous" and amb["counts_as_rejection"]
    one = pred(rev_t, "ambiguous", alts=["x"])
    one["residual_summary"] = {"surviving": ["rms"]}
    assert not judge.score_target(p, rev_t, one)["counts_as_rejection"]
    assert not judge.score_target(p, rev_t, pred(rev_t, "ambiguous"))["counts_as_rejection"]
    for status in ("timeout", "invalid_response", "internal_error"):
        assert judge.score_target(p, rms_t, pred(rms_t, status))["outcome"] == status
    assert judge.score_target(p, rms_t, pred(layer_t, "abstained"))["outcome"] == "invalid_response"
    bad = pred(rms_t, eps=1.3e-5)
    bad["ir_or_null"]["parameters"]["epsilon"] = 5.0
    assert judge.score_target(p, rms_t, bad)["outcome"] == "invalid_response"
    assert entry(p, rms_t)["params"]["epsilon"] == 1.3e-5

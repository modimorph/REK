"""Independent review-01 reproductions for scoring, seal, single-use evaluation and GPU-evidence trust; each scenario runs a one-target dev run inside a throwaway copy of the project."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodian import challenge, judge, manifest

COPY = ("src", "custodian", "protocols", "fixtures", "locks", "pyproject.toml")

DRIVER = r'''
import json, shutil, sys
from pathlib import Path
T = Path(sys.argv[1])
sys.path[:0] = [str(T / "src")]
from rek.evaluation import pipeline as P, seal as S
from rek.evidence.store import RunStore, read_json, atomic_write_json
from rek.emit.cpu import render_cpu
from rek.emit.triton_gpu import render_triton
from rek import contracts as C
scenario = sys.argv[2]
run = T / "runs" / "rv"
P.freeze(run, mode="development", cases=[{"family": "rms", "params": {"epsilon": 3e-4}}], seed=5, device="cpu")
P.discover(run, seed=0)
tid = read_json(run / "challenge.json")["ids"][0]
out = {}
if scenario == "emitter_swap":
    emit = T / "src" / "rek" / "emit" / "cpu.py"
    emit.write_bytes(emit.read_bytes() + b"\nREVIEW_SWAPPED = 1\n")
try:
    P.seal(run)
    out["seal_ok"] = True
except C.IntegrityError:
    out["seal_ok"] = False
if scenario == "discover_after_seal":
    try:
        P.discover(run)
        out["discover_after_seal"] = "allowed"
    except C.IntegrityError:
        out["discover_after_seal"] = "refused"
if scenario == "forge_seal":
    d = read_json(run / "decisions" / f"{tid}.json")
    d["ir_or_null"]["parameters"]["epsilon"] = 6e-4
    atomic_write_json(run / "decisions" / f"{tid}.json", d)
    ir = C.validate_ir(d["ir_or_null"])
    st = RunStore(run)
    arts = {tid: {"cpu": st.put_artifact(render_cpu(ir), "kernel_cpu.py"), "gpu": st.put_artifact(render_triton(ir), "kernel_triton.py")}}
    atomic_write_json(run / "commitments" / "seal.json", S.build_seal(run, read_json(run / "challenge.json")["commitment"], P.investigator_hash(), arts))
if scenario == "plant_cpu":
    atomic_write_json(run / "checks" / "cpu_results" / f"{tid}.json", {"pass": False, "max_norm_error": 99.0})
if scenario == "plant_gpu":
    atomic_write_json(run / "checks" / "gpu_results" / f"{tid}.json", {"pass": True, "max_norm_error": 0.0, "custom_dispatch": True, "device": "NVIDIA GeForce RTX 4090", "failure_classes": []})
if out["seal_ok"]:
    ev = P.evaluate(run, device="cpu")
    out["evaluate_ok"] = ev["ok"]
    t = read_json(run / "results" / "targets.json").get(tid, {}) if (run / "results" / "targets.json").exists() else {}
    out["outcome"] = t.get("outcome")
    out["cpu_max_norm_error"] = t.get("cpu_max_norm_error")
if scenario == "reevaluate":
    true_eps = read_json(run / "results" / "targets.json")[tid]["true_params"]["epsilon"]
    rj = read_json(run / "run.json"); rj["state"] = "DISCOVERING"; atomic_write_json(run / "run.json", rj)
    d = read_json(run / "decisions" / f"{tid}.json"); d["ir_or_null"]["parameters"]["epsilon"] = 2 * true_eps
    atomic_write_json(run / "decisions" / f"{tid}.json", d)
    (run / "checks" / "cpu_judged.json").unlink()
    shutil.rmtree(run / "checks" / "cpu_results")
    P.seal(run)
    ev2 = P.evaluate(run, device="cpu")
    out["second_evaluate_ok"] = ev2["ok"]
    out["second_outcome"] = read_json(run / "results" / "targets.json")[tid]["outcome"]
if scenario == "plant_gpu":
    P.report(run)
    out["E8_points"] = read_json(run / "summary.json")["engineering"]["rows"]["E8"]["points"]
print("RESULT " + json.dumps(out))
'''


def run_scenario(tmp_path, scenario):
    proj = tmp_path / "proj"
    proj.mkdir()
    for name in COPY:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, proj / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, proj / name)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    p = subprocess.run([sys.executable, str(driver), str(proj), scenario], capture_output=True, text=True, timeout=600, cwd=tmp_path)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, p.stderr[-3000:]
    return json.loads(lines[-1][7:])


@pytest.fixture
def control_dev(tmp_path):
    private = tmp_path / "private"
    public = challenge.create_dev(private, tmp_path / "public", ["reverse"], seed=11)
    tid = public["ids"][0]
    assert manifest.entry(private, tid)["kind"] == "control"
    return private, tid


def _pred(tid, status, rejected, surviving):
    return {
        "id": tid, "status": status, "ir_or_null": None, "parameter_interval": None, "observations": [],
        "rejected_alternatives": rejected, "residual_summary": {"surviving": surviving},
        "budget_used": None, "stop_reason": "", "solver_hash": "x",
    }


def test_ambiguous_control_without_surviving_alternatives_is_not_rejection(control_dev):
    private, tid = control_dev
    s = judge.score_target(private, tid, _pred(tid, "ambiguous", [{"family": "rms"}], []))
    assert s["counts_as_rejection"] is False


def test_unjustified_abstention_is_not_rejection(control_dev):
    private, tid = control_dev
    s = judge.score_target(private, tid, {"id": tid, "status": "abstained"})
    assert s["counts_as_rejection"] is False


def test_crashed_control_is_not_rejection(control_dev):
    private, tid = control_dev
    s = judge.score_target(private, tid, _pred(tid, "internal_error", [{"family": "rms"}], ["rms", "l2"]))
    assert s["counts_as_rejection"] is False


def test_discover_after_seal_is_refused(tmp_path):
    r = run_scenario(tmp_path, "discover_after_seal")
    assert r["discover_after_seal"] == "refused"


def test_rebuilt_seal_after_seal_is_detected(tmp_path):
    r = run_scenario(tmp_path, "forge_seal")
    assert r["evaluate_ok"] is False


def test_second_evaluation_of_same_commitment_is_refused(tmp_path):
    r = run_scenario(tmp_path, "reevaluate")
    assert r["second_evaluate_ok"] is False


def test_emitter_change_after_discover_blocks_seal(tmp_path):
    r = run_scenario(tmp_path, "emitter_swap")
    assert r["seal_ok"] is False or r.get("evaluate_ok") is False


def test_planted_cpu_result_is_not_trusted(tmp_path):
    r = run_scenario(tmp_path, "plant_cpu")
    assert r["cpu_max_norm_error"] != 99.0


def test_planted_gpu_result_earns_no_gpu_points(tmp_path):
    r = run_scenario(tmp_path, "plant_gpu")
    assert r["E8_points"] == 0

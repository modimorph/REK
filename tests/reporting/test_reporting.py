"""Reporting tests: fixed denominators, undefined precision without positives and no GPU points without device evidence."""
from rek import contracts as C
from rek.evidence.report import build_summary, render_report
from rek.evidence.store import RunStore, atomic_write_json


def fake_run(tmp_path, n_identified=0, gpu=False):
    run = tmp_path / "runs" / "rep"
    ids = [f"{i:016x}" for i in range(16)]
    with RunStore(run) as st:
        st.set_state("FROZEN", mode="final")
        atomic_write_json(run / "challenge.json", {"commitment": "c" * 64, "ids": ids})
        targets = {}
        for i, t in enumerate(ids):
            supported = i < 12
            identified = i < n_identified
            dec = {"id": t, "status": "identified" if identified else "abstained", "ir_or_null": C.make_ir("rms", 1e-5) if identified else None, "budget_used": {"queries": 10, "elements": 500, "seconds": 0.1}, "stop_reason": "x"}
            atomic_write_json(run / "decisions" / f"{t}.json", dec)
            targets[t] = {
                "true_class": "supported" if supported else "control",
                "true_family": "rms" if supported else "reverse",
                "outcome": ("recovered" if identified else "abstained_miss") if supported else "abstained_correct",
                "cpu_pass": identified,
                "gpu_pass": gpu and identified,
                "gpu_attempted": gpu and identified,
                "predicted_family": "rms" if identified else None,
            }
        atomic_write_json(run / "results" / "targets.json", targets)
    return run


def test_counts_sum_to_16_and_denominators_fixed(tmp_path):
    s = build_summary(fake_run(tmp_path, n_identified=5))
    r = s["research"]
    assert r["recovery"] == {"numerator": 5, "denominator": 12}
    assert r["rejection"] == {"numerator": 4, "denominator": 4}
    assert sum(r["status_counts"].values()) == 16
    assert sum(r["outcome_counts"].values()) == 16
    assert len(s["targets"]) == 16


def test_no_positive_predictions_gives_undefined_precision(tmp_path):
    s = build_summary(fake_run(tmp_path, n_identified=0))
    assert s["research"]["precision"] is None
    assert "Precision undefined" in render_report(s)


def test_missing_gpu_earns_no_gpu_points(tmp_path):
    s = build_summary(fake_run(tmp_path, n_identified=8, gpu=False))
    rows = s["engineering"]["rows"]
    assert rows["E8"]["points"] == 0 and rows["E9"]["points"] == 0 and rows["E10"]["points"] == 0
    assert s["grade"] != "useful" and s["grade"] != "strong"


def test_gpu_pass_without_custom_dispatch_proof_earns_nothing(tmp_path):
    s = build_summary(fake_run(tmp_path, n_identified=8, gpu=True))
    assert s["engineering"]["rows"]["E8"]["points"] == 0


def test_partial_run_report_renders(tmp_path):
    run = tmp_path / "runs" / "empty"
    with RunStore(run) as st:
        st.set_state("PREFLIGHT", mode="final")
    s = build_summary(run)
    text = render_report(s)
    assert "REK v1 run report" in text and s["research"]["recovery"]["denominator"] == 12


def dev_run(tmp_path, n_sup=20, n_ctl=4, gpu=False):
    run = tmp_path / "runs" / "devrep"
    ids = [f"{i:016x}" for i in range(n_sup + n_ctl)]
    with RunStore(run) as st:
        st.set_state("REPORTED", mode="development")
        atomic_write_json(run / "challenge.json", {"commitment": "c" * 64, "ids": ids})
        targets = {}
        for i, t in enumerate(ids):
            sup = i < n_sup
            atomic_write_json(run / "decisions" / f"{t}.json", {"id": t, "status": "identified" if sup else "abstained", "ir_or_null": None, "budget_used": {"queries": 1, "elements": 1, "seconds": 0.1}, "stop_reason": "x"})
            targets[t] = {"true_class": "supported" if sup else "control", "outcome": "recovered" if sup else "abstained_correct", "gpu_pass": gpu and sup, "gpu_attempted": gpu and sup}
        atomic_write_json(run / "results" / "targets.json", targets)
    return run


def test_final_with_nine_judged_keeps_fixed_denominators(tmp_path):
    run = tmp_path / "runs" / "fin"
    with RunStore(run) as st:
        st.set_state("FROZEN", mode="final")
        atomic_write_json(run / "results" / "targets.json", {f"{i:016x}": {"true_class": "supported", "outcome": "recovered"} for i in range(9)})
    r = build_summary(run)["research"]
    assert r["recovery"] == {"numerator": 9, "denominator": 12}
    assert r["rejection"]["denominator"] == 4
    assert r["gpu_coverage"]["denominator"] == 12
    assert "Development denominators" not in render_report(build_summary(run))


def test_dev_run_uses_released_counts(tmp_path):
    s = build_summary(dev_run(tmp_path, gpu=True))
    r = s["research"]
    assert r["recovery"] == {"numerator": 20, "denominator": 20}
    assert r["rejection"] == {"numerator": 4, "denominator": 4}
    assert r["gpu_coverage"]["denominator"] == 20
    assert r["denominators"] == {"basis": "development", "supported": 20, "control": 4, "total": 24}
    assert "Development denominators: 20 supported, 4 controls, 24 targets" in render_report(s)


def test_suffix_leaves_originals_byte_identical(tmp_path):
    import hashlib
    import json
    from rek.evidence.report import write_suffixed

    run = dev_run(tmp_path)
    atomic_write_json(run / "summary.json", {"old": 1})
    (run / "REPORT.md").write_text("old\n")
    st = RunStore(run)
    st.build_manifest()
    names = ("summary.json", "REPORT.md", "manifest.json", "run.json", "events.jsonl")
    before = {n: hashlib.sha256((run / n).read_bytes()).hexdigest() for n in names}
    out = write_suffixed(run, "v2")
    after = {n: hashlib.sha256((run / n).read_bytes()).hexdigest() for n in names}
    assert before == after
    assert json.loads((run / "replay" / "summary.v2.json").read_text())["research"]["recovery"]["denominator"] == 20
    assert (run / "replay" / "REPORT.v2.md").exists() and out["ok"]

"""Build summary.json from validated run evidence, compute the hour-six scorecard without an LLM, and render REPORT.md."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from rek import contracts as C
from rek.evidence.store import RunStore, read_json, read_jsonl

TEST_GROUPS = ("contract", "isolation", "budget", "ir", "numerical", "science", "emitter", "device", "timing", "integrity", "resilience", "reporting")


def _j(path: Path, default=None):
    return read_json(path) if path.exists() else default


def group_pass(tests: dict, *groups: str) -> tuple[bool, list[str]]:
    ev = []
    ok = True
    for g in groups:
        r = tests.get(g)
        if not r or r.get("exit_code") != 0 or r.get("passed", 0) == 0:
            ok = False
        ev.append(f"checks/tests.json#{g}")
    return ok, ev


def build_summary(run: Path) -> dict:
    run = Path(run)
    st = RunStore(run)
    rj = st.run_json()
    mode = rj.get("mode", "unknown")
    ch = _j(run / "challenge.json", {})
    ids = ch.get("ids", [])
    decisions = {t: _j(run / "decisions" / f"{t}.json") for t in ids}
    targets = _j(run / "results" / "targets.json", {}) or {}
    tests = _j(run / "checks" / "tests.json", {}) or {}
    devices = _j(run / "devices.json", {}) or {}
    verify = _j(run / "checks" / "commitments_verify.json", {}) or {}
    timing = _j(run / "results" / "timing_summary.json")
    gpu_judged = _j(run / "checks" / "gpu_judged.json", {}) or {}
    from rek.evidence.integrity import bound_replay
    replay = bound_replay(run)
    ablation = _j(run / "checks" / "ablation.json")
    events = st.events()
    integrity_ok = bool(verify.get("ok")) if verify else None
    evaluate_count = sum(1 for e in events if e["event_type"] == "evaluation_start" and e.get("status") == "ok")
    results_verify = _j(run / "checks" / "results_verify.json", {}) or {}
    results_ok = results_verify.get("ok") is True

    supported = {t: r for t, r in targets.items() if r.get("true_class") == "supported"}
    controls = {t: r for t, r in targets.items() if r.get("true_class") == "control"}
    recovered = sorted(t for t, r in supported.items() if r.get("outcome") == "recovered")
    rejected = sorted(t for t, r in controls.items() if r.get("outcome") == "abstained_correct" or r.get("counts_as_rejection"))
    false_accepts = sorted(t for t, r in controls.items() if r.get("outcome") == "false_accept")
    positives = [t for t, d in decisions.items() if d and d.get("status") == "identified"]
    gpu_pass = sorted(t for t, r in targets.items() if r.get("gpu_pass") and r.get("outcome") == "recovered")
    gpu_attempted = sorted(t for t, r in targets.items() if r.get("gpu_attempted"))
    gpu_families = sorted({targets[t].get("predicted_family") for t in gpu_pass if targets[t].get("predicted_family")})
    gpu_res = {t: (_j(run / "checks" / "gpu_results" / f"{t}.json", {}) or {}) for t in gpu_pass}
    custom_proof = bool(gpu_pass) and all(r.get("custom_dispatch") for r in gpu_res.values())
    device_name = next((r.get("device") for r in gpu_res.values() if r.get("device")), None)
    on_4090 = bool(device_name) and "4090" in str(device_name)
    custom_proof = custom_proof and on_4090

    q = [((d or {}).get("budget_used") or {}).get("queries") for d in decisions.values()]
    q = [v for v in q if isinstance(v, int)]
    el = [((d or {}).get("budget_used") or {}).get("elements") for d in decisions.values()]
    el = [v for v in el if isinstance(v, int)]

    if mode == "final":
        n_sup, n_ctl, n_tot = 12, 4, 16
    else:
        n_sup, n_ctl, n_tot = len(supported), len(controls), len(targets)

    research = {
        "denominators": {"basis": "final_fixed" if mode == "final" else "development", "supported": n_sup, "control": n_ctl, "total": n_tot},
        "recovery": {"numerator": len(recovered), "denominator": n_sup},
        "rejection": {"numerator": len(rejected), "denominator": n_ctl},
        "false_accepts": len(false_accepts),
        "precision": None if not positives else {"numerator": len(recovered), "denominator": len(positives)},
        "positive_coverage": {"numerator": len(positives), "denominator": len(ids) or 16},
        "gpu_coverage": {"numerator": len(gpu_pass), "denominator": n_sup, "attempted": len(gpu_attempted)},
        "queries": {"total": sum(q) if q else None, "median": statistics.median(q) if q else None, "max": max(q) if q else None},
        "elements": {"total": sum(el) if el else None, "max": max(el) if el else None},
        "status_counts": _count(d.get("status") for d in decisions.values() if d),
        "outcome_counts": _count(r.get("outcome") for r in targets.values()),
    }

    E = {}

    results_gated = ("E5", "E6", "E7", "E8", "E9", "E10")

    def award(eid, pts, ok, evidence, note=""):
        if eid in results_gated:
            if not results_ok:
                note = (note + " " if note else "") + "results not verified by custodian receipt"
            ok = ok and results_ok
            evidence = evidence + ["checks/results_verify.json"]
        E[eid] = {"points": pts if ok else 0, "max": pts, "pass": bool(ok), "evidence": evidence, "note": note}

    gpu_doc = devices.get("gpu", {})
    award("E1", 5, (Path(__file__).resolve().parents[3] / "locks").exists() and devices.get("ok") and gpu_doc.get("status") not in (None, "not_attempted"), ["devices.json", "locks/"], f"gpu doctor status {gpu_doc.get('status')}")
    ok, ev = group_pass(tests, "contract", "isolation", "budget")
    award("E2", 10, ok, ev)
    ok, ev = group_pass(tests, "ir", "numerical")
    award("E3", 10, ok, ev)
    ok, ev = group_pass(tests, "science")
    award("E4", 10, ok and ablation is not None, ev + ["checks/ablation.json"])
    ok, ev = group_pass(tests, "integrity")
    award("E5", 10, ok and integrity_ok is True and evaluate_count == 1 and mode == "final", ev + ["checks/commitments_verify.json", "commitments/seal.json"], f"evaluations={evaluate_count} mode={mode}")
    all16 = len(ids) == 16 and all(decisions.values()) and len(targets) == 16
    award("E6", 10, all16, ["decisions/", "results/targets.json"], f"decisions={sum(1 for d in decisions.values() if d)} judged={len(targets)}")
    ok, ev = group_pass(tests, "emitter")
    cpu_repro = [r for r in replay.get("re_execution", []) if r.get("backend") == "cpu"]
    award("E7", 10, ok and bool(cpu_repro) and all(r["status"] == "reproduced" for r in cpu_repro), ev + ["replay/verify-*.json (embedded in summary.json)"])
    award("E8", 15, len(gpu_pass) >= 1 and custom_proof, ["results/targets.json", "checks/gpu_evidence/"], f"device={device_name}")
    award("E9", 5, len(gpu_families) >= 2 and custom_proof, ["results/targets.json"], f"families={gpu_families}")
    t_ok = bool(timing) and timing.get("status") not in (None, "unmeasured") and bool(timing.get("shapes"))
    award("E10", 5, t_ok, ["results/timing.jsonl", "results/timing_summary.json"])
    ok, ev = group_pass(tests, "resilience")
    award("E11", 5, ok and bool(replay.get("ok")), ev + ["replay/verify-*.json (embedded in summary.json)"])
    award("E12", 5, True, ["REPORT.md", "summary.json"], "rendered from this summary")
    points = sum(v["points"] for v in E.values())

    valid = integrity_ok is not False and mode == "final"
    rec, rej = len(recovered), len(rejected)
    passes = {k: E[k]["pass"] for k in E}
    if not valid:
        grade = "DEVELOPMENT_ONLY" if mode != "final" else "INVALID_EVALUATION"
    elif points >= 90 and rec >= 10 and rej == 4 and all(passes[k] for k in ("E8", "E9", "E10", "E11")):
        grade = "strong"
    elif points >= 70 and rec >= 8 and rej >= 3 and all(passes[k] for k in ("E2", "E5", "E8", "E11")):
        grade = "useful"
    elif rec >= 8 and rej >= 3 and all(passes[k] for k in ("E2", "E5", "E7", "E11")):
        grade = "cpu_research_milestone"
    else:
        grade = "partial"
    first_failed = next((k for k in E if not E[k]["pass"]), None)

    rows = []
    for t in ids:
        d = decisions.get(t) or {}
        r = targets.get(t, {})
        rows.append({
            "id": t,
            "decision": d.get("status"),
            "predicted_family": (d.get("ir_or_null") or {}).get("family"),
            "true_class": r.get("true_class"),
            "true_family": r.get("true_family"),
            "outcome": r.get("outcome"),
            "param_rel_error": r.get("param_rel_error"),
            "queries": (d.get("budget_used") or {}).get("queries"),
            "cpu_pass": r.get("cpu_pass"),
            "cpu_max_norm_error": r.get("cpu_max_norm_error"),
            "gpu_pass": r.get("gpu_pass"),
            "gpu_max_norm_error": r.get("gpu_max_norm_error"),
            "failure_class": r.get("failure_class"),
            "gpu_failure": ",".join(r.get("gpu_failure_classes") or []) or None,
            "reason": d.get("stop_reason"),
        })

    return {
        "schema": "rek.summary/1",
        "run_id": run.name,
        "mode": mode,
        "state": rj.get("state"),
        "created_utc": rj.get("created_utc"),
        "validity": "valid" if valid else ("DEVELOPMENT_ONLY" if mode != "final" else "INVALID_EVALUATION"),
        "evaluation_isolation": "procedurally_separated" if mode == "final" else "public_development",
        "task_commitment": ch.get("commitment"),
        "seal_digest": rj.get("seal_digest"),
        "solver_tree": (_j(run / "commitments" / "solver.json", {}) or {}).get("solver_tree"),
        "protocol_digest": (_j(run / "commitments" / "solver.json", {}) or {}).get("protocol_digest"),
        "devices": devices,
        "engineering": {"points": points, "max": 100, "rows": E, "first_failed": first_failed},
        "grade": grade,
        "research": research,
        "targets": rows,
        "gpu_validation": {k: v for k, v in gpu_judged.items() if not k.startswith("_")},
        "timing": timing,
        "ablation": ablation,
        "tests": tests,
        "replay": replay,
        "events": len(events),
    }


def write_suffixed(run: Path, suffix: str) -> dict:
    run = Path(run)
    if not suffix or not suffix.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"bad suffix: {suffix!r}")
    summary = build_summary(run)
    sp = run / "replay" / f"summary.{suffix}.json"
    rp = run / "replay" / f"REPORT.{suffix}.md"
    sp.parent.mkdir(exist_ok=True)
    sp.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    rp.write_text(render_report(summary), encoding="utf-8")
    return {"ok": True, "summary": sp.name, "report": rp.name, "recovery": summary["research"]["recovery"], "rejection": summary["research"]["rejection"], "gpu_coverage": summary["research"]["gpu_coverage"]}


def _count(it) -> dict:
    out: dict = {}
    for v in it:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def _frac(d):
    if d is None:
        return "undefined"
    return f"{d['numerator']}/{d['denominator']}"


def render_report(s: dict) -> str:
    r = s["research"]
    e = s["engineering"]
    L = []
    banner = {"valid": "VALID (procedurally separated)", "DEVELOPMENT_ONLY": "DEVELOPMENT_ONLY", "INVALID_EVALUATION": "INVALID_EVALUATION"}[s["validity"]]
    L.append(f"# REK v1 run report: {s['run_id']}")
    L.append("")
    L.append(f"**Validity:** {banner} · **Grade:** {s['grade']} · **Engineering:** {e['points']}/100 · **Mode:** {s['mode']} · **State:** {s['state']}")
    L.append("")
    L.append(f"Recovery {_frac(r['recovery'])} · Rejection {_frac(r['rejection'])} · False accepts {r['false_accepts']} · Precision {_frac(r['precision'])} · Positive coverage {_frac(r['positive_coverage'])} · GPU coverage {_frac(r['gpu_coverage'])} (attempted {r['gpu_coverage']['attempted']})")
    if r.get("denominators", {}).get("basis") == "development":
        dn = r["denominators"]
        L.append("")
        L.append(f"Development denominators: {dn['supported']} supported, {dn['control']} controls, {dn['total']} targets (released counts from results/targets.json).")
    L.append("")
    L.append(f"Queries: total {r['queries']['total']}, median {r['queries']['median']}, max {r['queries']['max']}. Status counts: {r['status_counts']}. Outcomes: {r['outcome_counts']}.")
    L.append("")
    L.append(f"Task commitment `{s['task_commitment']}` · seal `{s['seal_digest']}` · solver tree `{s['solver_tree']}` · protocol `{s['protocol_digest']}`")
    L.append("")
    L.append("## Engineering scorecard")
    L.append("")
    L.append("| ID | Points | Pass | Evidence | Note |")
    L.append("|---|---:|---|---|---|")
    for k, v in e["rows"].items():
        L.append(f"| {k} | {v['points']}/{v['max']} | {'yes' if v['pass'] else 'no'} | {', '.join(v['evidence'])} | {v['note']} |")
    L.append("")
    L.append(f"First failed row: {e['first_failed']}")
    L.append("")
    L.append("## Targets")
    L.append("")
    L.append("| ID | Decision | Predicted | True class | True family | Outcome | e rel err | Queries | CPU | CPU max norm err | GPU | GPU max norm err | Failure | GPU failure class |")
    L.append("|---|---|---|---|---|---|---:|---:|---|---:|---|---:|---|---|")
    for t in s["targets"]:
        L.append("| " + " | ".join(_cell(t[k]) for k in ("id", "decision", "predicted_family", "true_class", "true_family", "outcome", "param_rel_error", "queries", "cpu_pass", "cpu_max_norm_error", "gpu_pass", "gpu_max_norm_error", "failure_class", "gpu_failure")) + " |")
    L.append("")
    L.append("## Development ablations (public development cases, not final evidence)")
    L.append("")
    if s.get("ablation"):
        L.append("| Policy | Successes | Cases | Median queries | Max queries | Seconds |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for pol, a in s["ablation"].get("policies", {}).items():
            L.append(f"| {pol} | {a.get('successes')} | {a.get('cases', a.get('total'))} | {a.get('median_queries')} | {a.get('max_queries')} | {_cell(a.get('seconds'))} |")
        ro = (s["ablation"].get("real_oracle") or {}).get("policies") or {}
        if ro:
            L.append("")
            L.append("Same comparison against the custodian oracle worker on public dev challenges (20 supported + 4 controls each):")
            L.append("")
            L.append("| Dev run | Recovered | Controls rejected | False accepts | Median queries | Max queries | Total queries |")
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, a in ro.items():
                L.append(f"| {name} | {a.get('recovered')} | {a.get('rejected_controls')} | {a.get('false_accepts')} | {a.get('median_queries')} | {a.get('max_queries')} | {a.get('total_queries')} |")
    else:
        L.append("null: ablation not recorded for this run")
    L.append("")
    L.append("## Timing")
    L.append("")
    t = s.get("timing")
    if t and t.get("shapes"):
        L.append(f"Target {t.get('target')} ({t.get('selection_rule')}). Comparator: {t.get('comparator')}.")
        L.append("")
        L.append("| Shape | Reps/block | Pairs | Candidate median us | p10-p90 | Baseline median us | p10-p90 | Median ratio base/cand | 95% bootstrap | Verdict | Flags |")
        L.append("|---|---:|---:|---:|---|---:|---|---:|---|---|---|")
        for sh in t["shapes"]:
            L.append("| " + " | ".join(_cell(sh.get(k)) for k in ("shape", "reps", "pairs", "cand_median_us", "cand_p10_p90", "base_median_us", "base_p10_p90", "median_ratio", "ci95", "verdict", "flags")) + " |")
    else:
        L.append(f"null: {((t or {}).get('reason')) or 'timing not measured'}")
    L.append("")
    L.append("## Execution support")
    L.append("")
    d = s.get("devices", {})
    L.append(f"- CPU: {d.get('cpu', {}).get('machine')} · Python {d.get('cpu', {}).get('python')} · NumPy {d.get('cpu', {}).get('numpy')} · class `reference`/`interpreted` for the oracle and solver, standalone NumPy source for emitted CPU code.")
    g = d.get("gpu", {})
    L.append(f"- GPU doctor: status {g.get('status')} · device {(g.get('device') or {}).get('name') if isinstance(g.get('device'), dict) else g.get('device')} · torch {g.get('torch')} · triton {g.get('triton')} · class `custom` for emitted Triton kernels, `graph` for the PyTorch eager baseline.")
    L.append("")
    L.append("## Integrity and replay")
    L.append("")
    rp = s.get("replay") or {}
    L.append(f"- Event chain: {(rp.get('chain') or {}).get('ok')} · manifest: {(rp.get('manifest') or {}).get('ok')} · seal: {(rp.get('seal') or {}).get('ok')}")
    for x in rp.get("re_execution", []):
        L.append(f"- Replay {x['backend']} {x['target']}: {x['status']}")
    L.append("")
    L.append("## Tests")
    L.append("")
    L.append("| Group | Exit | Passed | Failed | Skipped |")
    L.append("|---|---:|---:|---:|---:|")
    for gname in TEST_GROUPS:
        tr = s.get("tests", {}).get(gname)
        if tr:
            L.append(f"| {gname} | {tr.get('exit_code')} | {tr.get('passed')} | {tr.get('failed')} | {tr.get('skipped')} |")
        else:
            L.append(f"| {gname} | null | null | null | null |")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Closed-set identification over eight public families with rejection; no claim about arbitrary kernels or novel structure.")
    L.append("- Procedurally separated evaluation only: the same author wrote solver and custodian and both share one filesystem. Not independently blind.")
    L.append("- Finite holdout suites establish `verified_on_suite`, never a proof. Timing intervals describe this session on this card only.")
    if r.get("denominators", {}).get("basis") == "development":
        L.append("- Development denominators are the released counts of this run; misses of every kind stay in them. Final runs fix 12 supported and 4 controls.")
    else:
        L.append("- Recovery denominators are fixed at 12 supported and 4 controls; misses of every kind stay in the denominators.")
    return "\n".join(L) + "\n"


def _cell(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_cell(x) for x in v) + "]"
    return str(v)

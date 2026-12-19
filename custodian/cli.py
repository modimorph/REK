"""Custodian command line used by the coordinator through a subprocess: create challenges, verify commitments, judge CPU and GPU outputs and score sealed decisions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from custodian import challenge, gpu_evidence, holdout, judge, ledger  # noqa: E402
from rek.contracts import canonical_json, loads_strict  # noqa: E402

GPU_EVIDENCE_REQUIRED = ("custom_dispatch",)


def _load(path: Path):
    return loads_strict(path.read_bytes())


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def _artifact(run: Path, digest: str) -> Path:
    files = list((run / "artifacts" / digest).glob("*"))
    if len(files) != 1:
        raise RuntimeError("artifact missing")
    return files[0]


def _aggregate(results: list) -> dict:
    passed = [r for r in results if r.get("pass")]
    norms = [r.get("max_norm_error") for r in results if isinstance(r.get("max_norm_error"), float)]
    classes = sorted({r.get("failure_class") for r in results if not r.get("pass") and r.get("failure_class")})
    worst = max((r for r in results if isinstance(r.get("max_norm_error"), float)), key=lambda r: r["max_norm_error"], default=None)
    return {
        "cases": len(results),
        "passed": len(passed),
        "pass": len(results) == 192 and len(passed) == 192,
        "max_norm_error": max(norms) if norms else None,
        "failure_classes": classes,
        "worst_case": None if worst is None else {k: worst.get(k) for k in ("case_id", "max_norm_error", "max_abs_error", "worst_index", "expected_at_worst", "actual_at_worst", "failing_count")},
    }


def _write_cases(run: Path, tid: str, impl: str, results: list) -> None:
    path = run / "results" / f"cases_{impl}" / f"{tid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    lines = []
    for r in results:
        key = (tid, impl, r["case_id"])
        if key in seen:
            raise RuntimeError("duplicate case result")
        seen.add(key)
        lines.append(canonical_json({"target": tid, "impl": impl, **r}))
    path.write_bytes(b"\n".join(lines) + b"\n")


def cmd_create(a) -> dict:
    if a.mode == "final":
        pub = challenge.create_final(a.private, a.public)
    else:
        cases = _load(Path(a.cases))
        pub = challenge.create_dev(a.private, a.public, cases, a.seed)
    return {"ok": True, "commitment": pub["commitment"], "targets": len(pub["ids"])}


def cmd_verify(a) -> dict:
    run = Path(a.run)
    ch = _load(run / "challenge.json")
    r = judge.verify_commitments(a.private, ch, run)
    receipt = ledger.check_seal_receipt(a.private, run)
    return {"ok": bool(r["ok"]) and receipt["ok"], "task": r["task"], "seal": r["seal"], "receipt": receipt}


def cmd_receipt_seal(a) -> dict:
    run = Path(a.run)
    ch = _load(run / "challenge.json")
    r = judge.verify_commitments(a.private, ch, run)
    if not r["ok"]:
        return {"ok": False, "error": "seal_not_verifiable", "task": r["task"], "seal": r["seal"]}
    try:
        return ledger.receipt_seal(a.private, run)
    except FileExistsError:
        return {"ok": False, "error": "seal_receipt_exists"}


def cmd_evaluation_start(a) -> dict:
    run = Path(a.run)
    receipt = ledger.check_seal_receipt(a.private, run)
    if not receipt["ok"]:
        return {"ok": False, "error": "seal_receipt_mismatch", "problems": receipt["problems"]}
    return ledger.start_evaluation(a.private, run, bool(a.resuming))


def _sealed(a) -> tuple[Path, dict]:
    run = Path(a.run)
    receipt = ledger.check_seal_receipt(a.private, run)
    if not receipt["ok"]:
        raise RuntimeError("seal receipt check failed: " + "; ".join(receipt["problems"]))
    return run, _load(run / "commitments" / "seal.json")


def _publish(path: Path, agg: dict) -> None:
    if not ledger.run_copy_matches(path, agg):
        _write_json(path, agg)


def cmd_judge_cpu(a) -> dict:
    run, seal = _sealed(a)
    out = {}
    for tid, art in sorted(seal["artifacts"].items()):
        if not art.get("cpu"):
            continue
        agg = ledger.load_result(a.private, "cpu", tid, art["cpu"])
        if agg is None:
            results = judge.judge_cpu(a.private, tid, _artifact(run, art["cpu"]))
            _write_cases(run, tid, "cpu", results)
            agg = _aggregate(results)
            ledger.store_result(a.private, "cpu", tid, art["cpu"], agg)
        _publish(run / "checks" / "cpu_results" / f"{tid}.json", agg)
        out[tid] = agg["pass"]
    return {"ok": True, "judged": len(out), "passed": sum(1 for v in out.values() if v)}


def cmd_export_gpu(a) -> dict:
    run, seal = _sealed(a)
    n = 0
    for tid in [t for t in a.targets.split(",") if t]:
        if not seal["artifacts"].get(tid, {}).get("gpu"):
            continue
        dest = run / "checks" / "gpu_inputs" / f"{tid}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **{cid: x for cid, x in holdout.cases(a.private, tid)})
        n += 1
    return {"ok": True, "exported": n}


def cmd_judge_gpu(a) -> dict:
    run, seal = _sealed(a)
    out = {}
    for tid, art in sorted(seal["artifacts"].items()):
        if not art.get("gpu"):
            continue
        agg_path = run / "checks" / "gpu_results" / f"{tid}.json"
        out_npz = run / "checks" / "gpu_outputs" / f"{tid}.npz"
        ev_path = run / "checks" / "gpu_evidence" / f"{tid}.json"
        ev = _load(ev_path) if ev_path.exists() else {}
        if out_npz.exists():
            with np.load(out_npz) as z:
                outputs = {k: z[k] for k in z.files}
            results = judge.judge_gpu_outputs(a.private, tid, outputs)
        else:
            cls = ev.get("error_class", "runtime_error")
            results = [{"case_id": cid, "path": "gpu", "pass": False, "reason": "no_device_output", "failure_class": cls} for cid, _ in holdout.cases(a.private, tid)]
        _write_cases(run, tid, "gpu", results)
        agg = _aggregate(results)
        agg["custom_dispatch"] = bool(ev.get("custom_dispatch"))
        agg["device"] = (ev.get("device") or {}).get("name") if isinstance(ev.get("device"), dict) else ev.get("device")
        problems = gpu_evidence.gpu_evidence_problems(run, tid, art["gpu"], ev) if out_npz.exists() else []
        if problems:
            agg["integrity_problems"] = problems
        if not agg["custom_dispatch"] or problems:
            agg["pass"] = False
            agg.setdefault("failure_classes", []).append("integrity_error")
            agg["failure_classes"] = sorted(set(agg["failure_classes"]))
        ledger.store_result(a.private, "gpu", tid, art["gpu"], agg)
        _publish(agg_path, agg)
        out[tid] = agg["pass"]
    return {"ok": True, "status": "judged", "attempted": len(out), "passed": sum(1 for v in out.values() if v)}


def cmd_score(a) -> dict:
    run, seal = _sealed(a)
    ch = _load(run / "challenge.json")
    targets = {}
    for tid in ch["ids"]:
        dpath = run / "decisions" / f"{tid}.json"
        pred = _load(dpath) if dpath.exists() else {}
        s = judge.score_target(a.private, tid, pred)
        art = seal["artifacts"].get(tid) or {}
        cpu = ledger.load_result(a.private, "cpu", tid, art.get("cpu")) if art.get("cpu") else None
        gpu = ledger.load_result(a.private, "gpu", tid, art.get("gpu")) if art.get("gpu") else None
        s["predicted_family"] = (pred.get("ir_or_null") or {}).get("family") if isinstance(pred, dict) else None
        s["cpu_pass"] = None if cpu is None else bool(cpu["pass"])
        s["cpu_max_norm_error"] = None if cpu is None else cpu["max_norm_error"]
        s["gpu_attempted"] = gpu is not None
        s["gpu_pass"] = None if gpu is None else bool(gpu["pass"])
        s["gpu_max_norm_error"] = None if gpu is None else gpu["max_norm_error"]
        s["failure_class"] = None
        if s["outcome"] == "recovered" and not s["cpu_pass"]:
            s["outcome"] = "numeric_mismatch"
            s["failure_class"] = "numeric_mismatch"
        elif s["outcome"] in ("wrong_family", "wrong_parameter"):
            s["failure_class"] = s["outcome"]
        elif s["outcome"] in ("timeout",):
            s["failure_class"] = "timeout"
        elif s["outcome"] == "abstained_miss":
            s["failure_class"] = "unsupported"
        if gpu is not None and not gpu["pass"]:
            s["gpu_failure_classes"] = gpu.get("failure_classes")
        targets[tid] = s
    _write_json(run / "results" / "targets.json", targets)
    ledger.receipt_results(a.private, run)
    return {"ok": True, "targets": len(targets)}


def cmd_verify_results(a) -> dict:
    r = ledger.verify_results(a.private, Path(a.run))
    return {"ok": r["ok"], "problems": r["problems"]}


def cmd_receipt_report(a) -> dict:
    return ledger.receipt_report(a.private, Path(a.run))


def cmd_receipt_report_intent(a) -> dict:
    return ledger.receipt_report_intent(a.private, Path(a.run), a.plan)


def cmd_anchors(a) -> dict:
    return ledger.check_anchors(a.private, Path(a.run))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="custodian")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create")
    p.add_argument("--mode", choices=["final", "dev"], required=True)
    p.add_argument("--private", required=True)
    p.add_argument("--public", required=True)
    p.add_argument("--cases")
    p.add_argument("--seed", type=int, default=0)
    for name in ("verify", "receipt-seal", "evaluation-start", "verify-results", "receipt-report", "receipt-report-intent", "anchors", "judge-cpu", "judge-gpu", "score", "export-gpu"):
        p = sub.add_parser(name)
        p.add_argument("--private", required=True)
        p.add_argument("--run", required=True)
        if name == "export-gpu":
            p.add_argument("--targets", required=True)
        if name == "receipt-report-intent":
            p.add_argument("--plan", required=True)
        if name == "evaluation-start":
            p.add_argument("--resuming", action="store_true")
    a = ap.parse_args(argv)
    fn = {"create": cmd_create, "verify": cmd_verify, "receipt-seal": cmd_receipt_seal, "evaluation-start": cmd_evaluation_start, "verify-results": cmd_verify_results, "receipt-report": cmd_receipt_report, "receipt-report-intent": cmd_receipt_report_intent, "anchors": cmd_anchors, "judge-cpu": cmd_judge_cpu, "judge-gpu": cmd_judge_gpu, "score": cmd_score, "export-gpu": cmd_export_gpu}[a.cmd]
    try:
        out = fn(a)
    except Exception as e:
        print(f"custodian {a.cmd} failed: {type(e).__name__}: {e}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": type(e).__name__}))
        return 4
    print(json.dumps(out, sort_keys=True))
    return 0 if out.get("ok") else 4


if __name__ == "__main__":
    sys.exit(main())

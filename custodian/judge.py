"""Custodian judge: verifies commitments and seals, runs emitted CPU modules in a fresh process, compares outputs and scores per-target predictions."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from rek.contracts import (
    CONTRACT,
    ContractError,
    canonical_json,
    compare,
    ir_digest,
    loads_strict,
    record_digest,
    sha256_hex,
    validate_ir,
)

from custodian import holdout
from custodian.challenge import commitment_of
from custodian.manifest import entry as manifest_entry
from custodian.manifest import load_manifest, load_salt

RUNNER = Path(__file__).resolve().parent / "cpu_runner.py"
PARAM_TOLERANCE = 0.01
SEAL_SCHEMA = "rek.seal/1"


def verify_task_commitment(private_dir, public_challenge) -> dict:
    problems = []
    manifest = load_manifest(private_dir)
    recomputed = commitment_of(load_salt(private_dir), manifest)
    if recomputed != public_challenge.get("commitment"):
        problems.append("commitment mismatch")
    if sorted(public_challenge.get("ids", [])) != sorted(manifest["targets"]):
        problems.append("id set mismatch")
    if list(public_challenge.get("ids", [])) != list(manifest["order"]):
        problems.append("id order mismatch")
    if public_challenge.get("contract") != CONTRACT.to_json():
        problems.append("contract mismatch")
    if public_challenge.get("mode") != manifest.get("mode"):
        problems.append("mode mismatch")
    return {"ok": not problems, "problems": problems, "recomputed": recomputed, "claimed": public_challenge.get("commitment")}


def _file_digest(path: Path):
    return sha256_hex(path.read_bytes()) if path.is_file() else None


def _artifact_present(run_dir: Path, digest: str) -> bool:
    folder = run_dir / "artifacts" / digest
    return folder.is_dir() and any(_file_digest(p) == digest for p in folder.iterdir())


def verify_seal(run_dir, public_challenge=None) -> dict:
    run_dir = Path(run_dir)
    problems = []
    seal_path = run_dir / "commitments" / "seal.json"
    if not seal_path.is_file():
        return {"ok": False, "problems": ["seal missing"]}
    try:
        seal = loads_strict(seal_path.read_bytes())
    except Exception:
        return {"ok": False, "problems": ["seal unreadable"]}
    keys = {"schema", "task_commitment", "predictions", "artifacts", "solver_hash", "digest"}
    if not isinstance(seal, dict) or set(seal) != keys or seal.get("schema") != SEAL_SCHEMA:
        return {"ok": False, "problems": ["seal malformed"]}
    if record_digest("rek.seal", seal) != seal["digest"]:
        problems.append("seal digest mismatch")
    preds = seal["predictions"]
    arts = seal["artifacts"]
    for tid, digest in preds.items():
        got = _file_digest(run_dir / "decisions" / f"{tid}.json")
        if got is None:
            problems.append(f"decision missing {tid}")
        elif got != digest:
            problems.append(f"decision changed {tid}")
        else:
            decision = loads_strict((run_dir / "decisions" / f"{tid}.json").read_bytes())
            if isinstance(decision, dict) and "solver_hash" in decision and decision["solver_hash"] != seal["solver_hash"]:
                problems.append(f"solver_hash differs in decision {tid}")
    decisions_dir = run_dir / "decisions"
    if decisions_dir.is_dir():
        for p in decisions_dir.glob("*.json"):
            if p.stem not in preds:
                problems.append(f"unsealed decision {p.stem}")
    if set(arts) != set(preds):
        problems.append("artifact and prediction ids differ")
    for tid, pair in arts.items():
        if not isinstance(pair, dict) or set(pair) != {"cpu", "gpu"}:
            problems.append(f"artifact entry malformed {tid}")
            continue
        for kind, digest in pair.items():
            if digest is not None and not _artifact_present(run_dir, digest):
                problems.append(f"artifact missing or changed {tid} {kind}")
    if public_challenge is not None:
        if seal["task_commitment"] != public_challenge.get("commitment"):
            problems.append("task commitment differs from challenge")
        if sorted(preds) != sorted(public_challenge.get("ids", [])):
            problems.append("sealed ids differ from challenge")
    return {"ok": not problems, "problems": problems}


def verify_commitments(private_dir, public_challenge, run_dir) -> dict:
    a = verify_task_commitment(private_dir, public_challenge)
    b = verify_seal(run_dir, public_challenge)
    return {"ok": a["ok"] and b["ok"], "task": a, "seal": b}


def _case_result(cid, exp, actual, path, **extra) -> dict:
    res = compare(exp, actual, path)
    res["case_id"] = cid
    res["failure_class"] = None if res["pass"] else "numeric_mismatch"
    res.update(extra)
    return res


def _failed(cid, path, reason, failure_class) -> dict:
    return {"case_id": cid, "path": path, "pass": False, "reason": reason, "failure_class": failure_class}


def judge_outputs(private_dir, tid, outputs: dict, path: str) -> list:
    results = []
    known = set()
    for cid, _ in holdout.cases(private_dir, tid):
        known.add(cid)
        if cid not in outputs:
            results.append(_failed(cid, path, "missing_case", "numeric_mismatch"))
            continue
        results.append(_case_result(cid, holdout.expected(private_dir, tid, cid), outputs[cid], path))
    for cid in sorted(set(outputs) - known):
        results.append(_failed(cid, path, "unknown_case", "integrity_error"))
    return results


def judge_gpu_outputs(private_dir, tid, outputs: dict) -> list:
    return judge_outputs(private_dir, tid, outputs, "gpu")


def judge_cpu(private_dir, tid, cpu_source_path, timeout=300, case_ids=None) -> list:
    all_cases = holdout.cases(private_dir, tid)
    chosen = [(c, x) for c, x in all_cases if case_ids is None or c in set(case_ids)]
    with tempfile.TemporaryDirectory(prefix="rek-judge-") as tmp:
        tmp = Path(tmp)
        module = tmp / "emitted_module.py"
        module.write_bytes(Path(cpu_source_path).read_bytes())
        in_npz, out_npz, meta_path = tmp / "in.npz", tmp / "out.npz", tmp / "meta.json"
        np.savez(in_npz, **{c: x for c, x in chosen})
        env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(RUNNER), str(module), str(in_npz), str(out_npz), str(meta_path)],
                cwd=tmp, env=env, capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return [_failed(c, "cpu", "timeout", "timeout") for c, _ in chosen]
        if proc.returncode != 0 or not meta_path.exists() or not out_npz.exists():
            return [_failed(c, "cpu", "runtime_failure", "runtime_error") for c, _ in chosen]
        meta = json.loads(meta_path.read_text())
        results = []
        with np.load(out_npz) as outs:
            produced = set(outs.files)
            for cid, x in chosen:
                if cid in meta["errors"]:
                    results.append(_failed(cid, "cpu", meta["errors"][cid], "runtime_error"))
                    continue
                if cid not in produced:
                    results.append(_failed(cid, "cpu", "missing_output", "runtime_error"))
                    continue
                unchanged = bool(meta["unchanged"].get(cid))
                res = _case_result(cid, holdout.expected(private_dir, tid, cid), outs[cid], "cpu", input_unchanged=unchanged)
                if not unchanged:
                    res["pass"] = False
                    res["reason"] = "input_mutated"
                    res["failure_class"] = "integrity_error"
                results.append(res)
        return results


def score_target(private_dir, tid, prediction) -> dict:
    ent = manifest_entry(private_dir, tid)
    true_class = ent["kind"]
    out = {
        "target_id": tid,
        "true_class": true_class,
        "true_family": ent["name"],
        "true_params": ent["params"],
        "family_correct": None,
        "param_rel_error": None,
        "param_ok": None,
        "counts_as_rejection": False,
    }
    status = prediction.get("status") if isinstance(prediction, dict) else None
    if not isinstance(prediction, dict) or prediction.get("id") != tid or status not in {
        "identified", "abstained", "ambiguous", "timeout", "invalid_response", "internal_error"
    }:
        out["outcome"] = "invalid_response"
        return out
    if status == "abstained":
        justified = bool(prediction.get("stop_reason")) and prediction.get("residual_summary") is not None
        if true_class != "control":
            out["outcome"] = "abstained_miss"
        else:
            out["outcome"] = "abstained_correct" if justified else "abstained_unjustified"
            out["counts_as_rejection"] = justified
        return out
    if status == "ambiguous":
        summary = prediction.get("residual_summary")
        surviving = summary.get("surviving") if isinstance(summary, dict) else None
        out["outcome"] = "ambiguous"
        out["counts_as_rejection"] = true_class == "control" and isinstance(surviving, list) and len(surviving) >= 2
        return out
    if status != "identified":
        out["outcome"] = status
        return out
    try:
        ir = validate_ir(prediction.get("ir_or_null"))
    except ContractError:
        out["outcome"] = "invalid_response"
        return out
    if true_class == "control":
        out["outcome"] = "false_accept"
        out["family_correct"] = False
        return out
    out["family_correct"] = ir["family"] == ent["name"]
    if not out["family_correct"]:
        out["outcome"] = "wrong_family"
        return out
    if "epsilon" in ent["params"]:
        true_eps = ent["params"]["epsilon"]
        out["param_rel_error"] = abs(ir["parameters"]["epsilon"] - true_eps) / true_eps
        out["param_ok"] = out["param_rel_error"] <= PARAM_TOLERANCE
    else:
        out["param_ok"] = True
    out["outcome"] = "recovered" if out["param_ok"] else "wrong_parameter"
    return out


def score_decisions(private_dir, decisions: dict) -> list:
    return [score_target(private_dir, tid, decisions.get(tid, {})) for tid in load_manifest(private_dir)["order"]]

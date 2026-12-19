"""Run lifecycle for REK v1: doctor, freeze, discover, seal, evaluate, bench, report and replay, with the custodian reached only through a subprocess."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from rek import contracts as C
from rek.evaluation import seal as S
from rek.evidence.store import RunStore, atomic_write_json, read_json, read_jsonl, utc_now, append_jsonl

PROJECT = S.PROJECT
PY = sys.executable
PROTOCOL_DIR = PROJECT / "protocols" / "v1"
WORKER_TEMPLATE_PREFIX = [".venv/bin/python", "-I", "custodian/oracle_worker.py", "--run-id"]


def log(msg: str) -> None:
    print(f"[rek {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return str(p)


def private_dir_for(run: Path) -> Path:
    from rek.evidence.integrity import chain_run_id

    return PROJECT / "private" / (chain_run_id(run) or run.name)


SUFFIXED = r"(REPORT\.[A-Za-z0-9_-]+\.md|summary\.[A-Za-z0-9_-]+\.json)"


def suffixed_extras(vb: dict) -> list[str]:
    import re

    return [f["file"] for f in vb["failures"] if f["code"] == "MANIFEST_FILE_EXTRA" and re.fullmatch(SUFFIXED, f.get("file", ""))]


def quarantine_suffixed_outputs(run: Path, names: list[str]) -> None:
    dest = run / "replay"
    if dest.is_symlink():
        raise C.IntegrityError("BUNDLE_SYMLINK: replay/ is a symbolic link")
    dest.mkdir(exist_ok=True)
    for name in names:
        path = run / name
        if path.is_file() and not path.is_symlink() and path.parent == run:
            path.replace(dest / ("quarantined-" + name))


def custodian(*args: str, timeout: int = 1800) -> dict:
    cmd = [PY, "-I", str(PROJECT / "custodian" / "cli.py"), *args]
    p = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, timeout=timeout)
    if p.stderr:
        sys.stderr.write(p.stderr[-4000:])
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        out = {"ok": False, "error": "custodian printed non-JSON", "stdout_tail": p.stdout[-500:]}
    out["_exit"] = p.returncode
    return out


def load_protocol() -> dict:
    proto = {}
    for p in sorted(PROTOCOL_DIR.glob("*.json")):
        proto[p.stem] = read_json(p)
    return proto


def gpu_families() -> list[str]:
    pol = PROTOCOL_DIR / "backend_policy.json"
    if pol.exists():
        return list(read_json(pol).get("gpu_families", []))
    return []


def cpu_doctor() -> dict:
    x = np.array([[3.0, 4.0], [1.0, -1.0]], dtype=np.float32)
    ref64 = x.astype(np.float64) / np.sqrt((x.astype(np.float64) ** 2).sum(axis=1, keepdims=True))
    exe32 = x / np.sqrt((x * x).sum(axis=1, keepdims=True))
    expected = np.array([[0.6, 0.8], [2 ** -0.5, -(2 ** -0.5)]])
    return {
        "float64_reference_ok": bool(np.allclose(ref64, expected, atol=1e-15)),
        "float32_execution_ok": bool(np.allclose(exe32, expected, atol=1e-6)),
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }


def gpu_doctor() -> dict:
    try:
        from rek.backends import remote_gpu
        from rek.emit.triton_gpu import render_triton
    except Exception as e:
        return {"status": "not_attempted", "reason": f"backend import failed: {type(e).__name__}"}
    if not remote_gpu.available():
        return {"status": "blocked", "reason": "no GPU runner configuration (private/gpu.json or REK_GPU_CONFIG)"}
    rng = np.random.Generator(np.random.PCG64(7))
    xs = {"doctor_w7_r3": rng.normal(size=(3, 7)).astype(np.float32), "doctor_w4096_r2": rng.normal(size=(2, 4096)).astype(np.float32)}
    ir = C.make_ir("rms", 1e-5)
    try:
        outputs, ev = remote_gpu.validate_on_gpu(f"doctor-{int(time.time())}", {"doctor_rms": render_triton(ir)}, xs)
    except Exception as e:
        return {"status": "blocked", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    dev = ev.get("device") or {}
    b = (ev.get("bundles") or {}).get("doctor_rms", {})
    checks = {}
    for k, x in xs.items():
        x64 = x.astype(np.float64)
        ref = (x64 / np.sqrt((x64 * x64).mean(axis=1, keepdims=True) + 1e-5)).astype(np.float32)
        got = (outputs.get("doctor_rms") or {}).get(k)
        checks[k] = C.compare(ref, got, "gpu")["pass"] if got is not None else False
    status = "validated" if all(checks.values()) and b.get("kernel_proof") else ("executed" if b.get("status") == "executed" else (b.get("status") or "blocked"))
    return {
        "status": status,
        "device": {"name": dev.get("device_name"), "capability": dev.get("capability"), "free_memory_bytes": dev.get("free_memory_bytes")},
        "torch": dev.get("torch"),
        "triton": dev.get("triton"),
        "cuda_runtime": dev.get("cuda_runtime"),
        "driver": (dev.get("gpu_state") or {}).get("driver_version"),
        "kernel_proof": b.get("kernel_proof"),
        "known_value_checks": checks,
        "job_id": (ev.get("job_identity") or {}).get("job_id"),
        "remote_pid": (ev.get("job_identity") or {}).get("remote_pid"),
    }


def doctor(device: str = "auto") -> dict:
    out = {"utc": utc_now(), "cpu": cpu_doctor()}
    if device in ("auto", "gpu", "cuda"):
        out["gpu"] = gpu_doctor()
    else:
        out["gpu"] = {"status": "not_attempted", "reason": "device=cpu"}
    out["ok"] = out["cpu"]["float64_reference_ok"] and out["cpu"]["float32_execution_ok"]
    return out


def freeze(run: Path, mode: str = "final", cases: list | None = None, seed: int | None = None, device: str = "auto") -> dict:
    run = Path(run)
    if run.exists() and (run / "run.json").exists():
        raise C.IntegrityError(f"run {run.name} already exists; a new challenge needs a new run id")
    with RunStore(run) as st:
        st.set_state("PREFLIGHT", mode=mode, project_rev=git_rev(), limits={"query_cap": C.QUERY_CAP, "element_cap": C.ELEMENT_CAP, "solver_seconds": C.SOLVER_SECONDS_CAP})
        doc = doctor(device)
        atomic_write_json(run / "devices.json", doc)
        st.event("doctor", status="ok" if doc["ok"] else "failed")
        proto = load_protocol()
        atomic_write_json(run / "protocol.json", proto)
        if mode == "development":
            st.set_state("DEVELOPMENT")
        solver = S.write_solver_commitment(run, {
            "protocol_digest": C.framed_digest("rek.protocol", [C.canonical_json(proto)]),
            "hardware_profile": C.framed_digest("rek.hardware", [C.canonical_json({"cpu": doc["cpu"], "gpu": {k: v for k, v in doc["gpu"].items() if k in ("device", "capability", "torch", "triton", "status")}})]),
            "gpu_families": gpu_families(),
            "interface_version": C.INTERFACE_VERSION,
        })
        st.event("solver_commitment", subject=solver["solver_tree"], evidence_ids=[solver["digest"]])
        priv = private_dir_for(run)
        args = ["create", "--mode", "final" if mode == "final" else "dev", "--private", str(priv), "--public", str(run)]
        if mode != "final":
            cf = run / "dev_cases.json"
            atomic_write_json(cf, cases or [])
            args += ["--cases", str(cf), "--seed", str(seed if seed is not None else 0)]
        pub = custodian(*args)
        if pub.get("_exit") != 0 or not (run / "challenge.json").exists():
            st.set_state("INVALID", reason="custodian failed to create challenge")
            raise C.IntegrityError(f"custodian create failed: {pub}")
        ch = read_json(run / "challenge.json")
        st.event("task_commitment", subject=ch["commitment"], evidence_ids=[ch["commitment"]])
        st.set_state("FROZEN", task_commitment=ch["commitment"], targets=len(ch["ids"]))
        return {"ok": True, "run": rel(run), "commitment": ch["commitment"], "targets": len(ch["ids"]), "solver_tree": solver["solver_tree"]}


def git_rev() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def investigator_hash() -> str:
    from rek.investigator.search import solver_hash
    return solver_hash()


def discover(run: Path, policy: str = "active", seed: int = 0) -> dict:
    from rek.investigator import solve
    from rek.oracle.client import OracleClient

    run = Path(run)
    with RunStore(run) as st:
        st.require_state("FROZEN", "DISCOVERING")
        sc = S.verify_solver_commitment(run)
        if not sc["ok"]:
            st.event("solver_commitment_check", status="failed", changed=sc.get("changed"))
            raise C.IntegrityError(f"solver changed since freeze: {sc.get('changed')}")
        if st.state() == "FROZEN":
            st.set_state("DISCOVERING")
        ch = read_json(run / "challenge.json")
        if ch["worker"] != WORKER_TEMPLATE_PREFIX + [run.name]:
            raise C.IntegrityError("challenge worker command is not the expected path-free form")
        worker = [PY if a == ".venv/bin/python" else a for a in ch["worker"]]
        counts: dict[str, int] = {}
        recorded = {e["subject"] for e in st.events() if e["event_type"] == "decision"}
        with OracleClient(worker, cwd=str(PROJECT)) as client:
            for tid in ch["ids"]:
                dpath = run / "decisions" / f"{tid}.json"
                if dpath.exists():
                    if tid not in recorded:
                        st.event("decision", subject=tid, status=read_json(dpath)["status"], evidence_ids=[C.sha256_hex(dpath.read_bytes())], recovered=True)
                        recorded.add(tid)
                    continue
                st.event("discover_start", subject=tid)
                t0 = time.monotonic()
                try:
                    pred = solve(client, tid, policy=policy, seed=seed)
                except Exception as e:
                    pred = {
                        "id": tid, "status": "internal_error", "ir_or_null": None, "parameter_interval": None,
                        "observations": [], "rejected_alternatives": [], "residual_summary": None,
                        "budget_used": None, "stop_reason": f"{type(e).__name__}: {str(e)[:200]}", "solver_hash": investigator_hash(),
                    }
                pred.setdefault("wall_seconds", round(time.monotonic() - t0, 3))
                pred["schema"] = C.PREDICTION_SCHEMA
                obs_path = run / "observations" / tid / "trace.json"
                atomic_write_json(obs_path, {"id": tid, "observations": pred.get("observations", [])})
                atomic_write_json(dpath, pred)
                counts[pred["status"]] = counts.get(pred["status"], 0) + 1
                st.event("decision", subject=tid, status=pred["status"], evidence_ids=[C.sha256_hex(dpath.read_bytes())])
                log(f"{tid}: {pred['status']} {(pred.get('ir_or_null') or {}).get('family', '')} q={((pred.get('budget_used') or {}).get('queries'))}")
        missing = [t for t in ch["ids"] if not (run / "decisions" / f"{t}.json").exists()]
        return {"ok": not missing, "run": rel(run), "status_counts": counts, "missing": missing}


def require_solver_unchanged(run: Path, st: RunStore, phase: str) -> None:
    sc = S.verify_solver_commitment(run)
    if not sc["ok"]:
        st.event("solver_commitment_check", status="failed", phase=phase, changed=sc.get("changed"))
        st.set_state("INVALID", reason=f"solver changed before {phase}")
        raise C.IntegrityError(f"solver changed since freeze: {sc.get('changed')}")


def seal(run: Path) -> dict:
    from rek.emit.cpu import render_cpu
    try:
        from rek.emit.triton_gpu import render_triton
    except Exception:
        render_triton = None

    run = Path(run)
    with RunStore(run) as st:
        st.require_state("DISCOVERING")
        require_solver_unchanged(run, st, "seal")
        ch = read_json(run / "challenge.json")
        for tid in ch["ids"]:
            if not (run / "decisions" / f"{tid}.json").exists():
                timeout_pred = {
                    "schema": C.PREDICTION_SCHEMA, "id": tid, "status": "timeout", "ir_or_null": None,
                    "parameter_interval": None, "observations": [], "rejected_alternatives": [],
                    "residual_summary": None, "budget_used": None, "stop_reason": "no decision before seal", "solver_hash": investigator_hash(),
                }
                atomic_write_json(run / "decisions" / f"{tid}.json", timeout_pred)
                st.event("decision", subject=tid, status="timeout", reason="filled at seal")
        enabled = set(read_json(run / "commitments" / "solver.json").get("gpu_families", []))
        artifacts = {}
        for tid in ch["ids"]:
            pred = read_json(run / "decisions" / f"{tid}.json")
            art = {"cpu": None, "gpu": None}
            if pred["status"] == "identified" and pred.get("ir_or_null"):
                ir = C.validate_ir(pred["ir_or_null"])
                art["cpu"] = st.put_artifact(render_cpu(ir), "kernel_cpu.py")
                if render_triton is not None and ir["family"] in enabled:
                    art["gpu"] = st.put_artifact(render_triton(ir), "kernel_triton.py")
            artifacts[tid] = art
        try:
            replay = make_replay_vectors(run, artifacts)
        except SealKernelError as e:
            discard_replay_outputs(run)
            detail = {"target": e.target, "failure_class": e.kind, "detail": e.detail[-300:], "artifact": artifacts[e.target]["cpu"]}
            st.event("seal_failed", subject=e.target, status="failed", evidence_ids=[artifacts[e.target]["cpu"]], **detail)
            st.set_state("INVALID", reason=f"kernel failed at seal: {e.kind}")
            return {"ok": False, "run": rel(run), "failure": detail, "failure_class": e.kind}
        sealed = S.build_seal(run, ch["commitment"], investigator_hash(), artifacts)
        atomic_write_json(run / "commitments" / "seal.json", sealed)
        rc = custodian("receipt-seal", "--private", str(private_dir_for(run)), "--run", str(run))
        if rc.get("_exit") != 0 or not rc.get("ok"):
            st.set_state("INVALID", reason="custodian refused the seal receipt")
            st.event("seal_receipt", status="refused")
            return {"ok": False, "run": rel(run), "integrity": rc}
        st.event("seal", subject=sealed["digest"], evidence_ids=[sealed["digest"]], replay=replay)
        st.set_state("SEALED", seal_digest=sealed["digest"])
        return {"ok": True, "run": rel(run), "seal": sealed["digest"], "cpu_artifacts": sum(1 for a in artifacts.values() if a["cpu"]), "gpu_artifacts": sum(1 for a in artifacts.values() if a["gpu"])}


REPLAY_SEED = 9001


class SealKernelError(RuntimeError):
    def __init__(self, target: str, kind: str, detail: str):
        super().__init__(f"{target}: {kind}: {detail}")
        self.target = target
        self.kind = kind
        self.detail = detail


def discard_replay_outputs(run: Path) -> None:
    for f in (run / "checks").glob("replay_*.npz"):
        f.unlink()


def replay_inputs() -> dict[str, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(REPLAY_SEED))
    out = {}
    for w in (1, 7, 128, 1025):
        out[f"r3w{w}"] = rng.normal(0, 2, size=(3, w)).astype(np.float32)
    return out


def make_replay_vectors(run: Path, artifacts: dict) -> dict:
    from rek.backends.cpu import CpuBackendError, run_cpu_module

    inputs = replay_inputs()
    (run / "checks").mkdir(parents=True, exist_ok=True)
    np.savez(run / "checks" / "replay_inputs.npz", **inputs)
    done = 0
    for tid, art in artifacts.items():
        if not art["cpu"]:
            continue
        try:
            outs = run_cpu_module(str(S.artifact_path(run, art["cpu"])), inputs)
        except CpuBackendError as e:
            raise SealKernelError(tid, e.kind, e.detail) from e
        np.savez(run / "checks" / f"replay_{tid}.npz", **outs)
        done += 1
    return {"targets": done, "seed": REPLAY_SEED}


def _remote():
    from rek.backends import remote_gpu
    return remote_gpu


def evaluate(run: Path, device: str = "auto") -> dict:
    run = Path(run)
    priv = private_dir_for(run)
    with RunStore(run) as st:
        if st.state() == "INVALID":
            return {"ok": False, "run": rel(run), "integrity": {"error": "run is INVALID"}}
        st.require_state("SEALED", "EVALUATING")
        require_solver_unchanged(run, st, "evaluate")
        resuming = st.state() == "EVALUATING"
        if not resuming:
            st.set_state("EVALUATING")
        v = custodian("verify", "--private", str(priv), "--run", str(run))
        atomic_write_json(run / "checks" / "commitments_verify.json", v)
        if not v.get("ok"):
            st.set_state("INVALID", reason="commitment verification failed before evaluation")
            st.event("verify_commitments", status="failed")
            return {"ok": False, "run": rel(run), "integrity": v}
        st.event("verify_commitments", status="ok")
        ev = custodian("evaluation-start", "--private", str(priv), "--run", str(run), *(["--resuming"] if resuming else []))
        if ev.get("_exit") != 0 or not ev.get("ok"):
            st.set_state("INVALID", reason="evaluation already started for this commitment")
            st.event("evaluation_start", status="refused")
            return {"ok": False, "run": rel(run), "integrity": ev}
        st.event("evaluation_start", status="resumed" if ev.get("resumed") else "ok")
        r = custodian("judge-cpu", "--private", str(priv), "--run", str(run), timeout=3600)
        atomic_write_json(run / "checks" / "cpu_judged.json", r)
        st.event("judge_cpu", status="ok" if r.get("_exit") == 0 else "failed")
        seal_rec = read_json(run / "commitments" / "seal.json")
        gpu_targets = sorted(t for t, a in seal_rec["artifacts"].items() if a.get("gpu"))
        gpu_summary = {"attempted": len(gpu_targets), "status": "not_attempted"}
        if gpu_targets and device != "cpu" and not (run / "checks" / "gpu_judged.json").exists():
            gpu_summary = run_gpu_validation(run, st, priv, seal_rec, gpu_targets)
        elif (run / "checks" / "gpu_judged.json").exists():
            gpu_summary = read_json(run / "checks" / "gpu_judged.json")
        s = custodian("score", "--private", str(priv), "--run", str(run))
        atomic_write_json(run / "checks" / "scored.json", s)
        st.event("score", status="ok" if s.get("_exit") == 0 else "failed")
        return {"ok": s.get("_exit") == 0, "run": rel(run), "gpu": {k: gpu_summary.get(k) for k in ("status", "attempted", "passed")}}


def run_gpu_validation(run: Path, st: RunStore, priv: Path, seal_rec: dict, targets: list[str]) -> dict:
    ex = custodian("export-gpu", "--private", str(priv), "--run", str(run), "--targets", ",".join(targets))
    if ex.get("_exit") != 0:
        res = {"status": "blocked", "reason": "input export failed", "attempted": len(targets), "passed": 0}
        atomic_write_json(run / "checks" / "gpu_judged.json", res)
        return res
    try:
        rg = _remote()
    except Exception as e:
        res = {"status": "blocked", "reason": f"backend import: {e}", "attempted": len(targets), "passed": 0}
        atomic_write_json(run / "checks" / "gpu_judged.json", res)
        return res
    out_dir = run / "checks" / "gpu_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in targets if not (out_dir / f"{t}.npz").exists()]
    if todo:
        bundles, inputs, subsets = {}, {}, {}
        for tid in todo:
            bundles[tid] = S.artifact_path(run, seal_rec["artifacts"][tid]["gpu"]).read_bytes()
            with np.load(run / "checks" / "gpu_inputs" / f"{tid}.npz") as z:
                for k in z.files:
                    inputs[f"{tid}.{k}"] = z[k]
            subsets[tid] = [f"{tid}.{k}" for k in sorted(k2.split(".", 1)[1] for k2 in inputs if k2.startswith(tid + "."))]
        job = f"{run.name}-val-{int(time.time())}"
        st.event("gpu_job_start", subject=",".join(todo), job_id=job)
        try:
            det = {tid: [c for c in subsets[tid] if c.endswith(("w4096_r09_c1", "w129_r09_c6", "w7_r01_c2"))] for tid in todo}
            outputs = evidence = None
            for attempt in (1, 2):
                job_a = job if attempt == 1 else f"{job}-retry"
                try:
                    outputs, evidence = rg.validate_on_gpu(job_a, bundles, inputs, determinism_cases=sorted(c for v in det.values() for c in v), bundle_cases=subsets)
                    st.event("gpu_job_attempt", subject=job_a, status="ok", attempt=attempt)
                    break
                except (TimeoutError, rg.BackendUnavailable, subprocess.TimeoutExpired) as te:
                    st.event("gpu_job_attempt", subject=job_a, status="transient_failure", attempt=attempt, error=f"{type(te).__name__}: {str(te)[:200]}")
                    if attempt == 2:
                        raise
            ident = evidence.get("job_identity")
            st.event("gpu_job_end", subject=",".join(todo), job_id=job, status=evidence.get("status", "unknown"), remote_pid=(ident or {}).get("remote_pid"))
            dev = evidence.get("device") or {}
            for tid in todo:
                b = (evidence.get("bundles") or {}).get(tid, {})
                outs = {cid.split(".", 1)[1]: arr for cid, arr in (outputs.get(tid) or {}).items()}
                if outs:
                    np.savez_compressed(out_dir / f"{tid}.npz", **outs)
                custom = bool(b.get("placement") == "custom" and b.get("kernel_proof") and b.get("all_device_ok") and b.get("all_input_unchanged") and b.get("all_separate_storage"))
                atomic_write_json(run / "checks" / "gpu_evidence" / f"{tid}.json", {
                    "custom_dispatch": custom,
                    "device": {"name": dev.get("device_name"), "capability": dev.get("capability"), "cuda_runtime": dev.get("cuda_runtime"), "torch": dev.get("torch"), "triton": dev.get("triton"), "driver": (dev.get("gpu_state") or {}).get("driver_version")},
                    "status": b.get("status"),
                    "placement": b.get("placement"),
                    "kernel_name": b.get("kernel_name"),
                    "profiler_cuda_kernels": b.get("profiler_cuda_kernels"),
                    "deterministic": b.get("deterministic"),
                    "determinism": b.get("determinism"),
                    "first_call_s": b.get("first_call_s"),
                    "guards": b.get("guards"),
                    "error": b.get("error"),
                    "error_class": "compile_error" if b.get("status") == "compile_error" else (None if outs else "runtime_error"),
                    "bundle_sha256": (evidence.get("bundle_sha256") or {}).get(tid),
                    "job_identity": {k: v for k, v in (ident or {}).items() if k in ("job_id", "job_sha256", "remote_pid", "remote_start_utc", "remote_end_utc", "remote_exit_code", "ssh_exit_code", "mac_start_utc", "mac_end_utc")},
                })
        except Exception as e:
            st.event("gpu_job_end", subject=",".join(todo), job_id=job, status="failed", error=type(e).__name__)
            for tid in todo:
                atomic_write_json(run / "checks" / "gpu_evidence" / f"{tid}.json", {"custom_dispatch": False, "error_class": classify_backend_error(e), "error": f"{type(e).__name__}: {str(e)[:500]}"})
    r = custodian("judge-gpu", "--private", str(priv), "--run", str(run))
    r["attempted"] = len(targets)
    atomic_write_json(run / "checks" / "gpu_judged.json", r)
    st.event("judge_gpu", status="ok" if r.get("_exit") == 0 else "failed")
    return r


def classify_backend_error(e: Exception) -> str:
    s = f"{type(e).__name__} {e}".lower()
    if "compil" in s:
        return "compile_error"
    if "timeout" in s:
        return "timeout"
    if "memory" in s:
        return "resource_limit"
    return "runtime_error"


def bench(run: Path) -> dict:
    run = Path(run)
    with RunStore(run) as st:
        st.require_state("EVALUATING", "BENCHMARKING")
        targets_path = run / "results" / "targets.json"
        if not targets_path.exists():
            return {"ok": False, "reason": "evaluate first"}
        targets = read_json(targets_path)
        eligible = sorted(t for t, r in targets.items() if r.get("gpu_pass") and r.get("cpu_pass") and r.get("outcome") == "recovered")
        if st.state() == "EVALUATING":
            st.set_state("BENCHMARKING")
        if not eligible:
            atomic_write_json(run / "results" / "timing_summary.json", {"status": "unmeasured", "reason": "no eligible GPU implementation"})
            return {"ok": True, "status": "unmeasured"}
        tid = eligible[0]
        seal_rec = read_json(run / "commitments" / "seal.json")
        src = S.artifact_path(run, seal_rec["artifacts"][tid]["gpu"]).read_bytes()
        ir = read_json(run / "decisions" / f"{tid}.json")["ir_or_null"]
        rg = _remote()
        from rek.evaluation import timing_stats as TS
        job = f"{run.name}-bench-{int(time.time())}"
        st.event("gpu_job_start", subject=tid, job_id=job, kind="bench")
        try:
            records = rg.bench_on_gpu(job, tid, src, ir)
        except Exception as e:
            st.event("gpu_job_end", subject=tid, job_id=job, kind="bench", status="failed", error=type(e).__name__)
            atomic_write_json(run / "results" / "timing_summary.json", {"status": "insufficient", "reason": f"bench job failed: {type(e).__name__}", "target": tid})
            return {"ok": False, "status": "insufficient"}
        ident = records.get("job_identity") or {}
        st.event("gpu_job_end", subject=tid, job_id=job, kind="bench", status=records.get("status", "unknown"), remote_pid=ident.get("remote_pid"))
        for shp in records.get("shapes", []):
            for pr in shp.get("pairs", []):
                append_jsonl(run / "results" / "timing.jsonl", {"target": tid, "shape": shp.get("shape"), **pr})
        an = TS.analyze_bench(records)
        rows = []
        for r in an["shapes"]:
            m = r.get("methods", {})
            c, bl = m.get("candidate", {}), m.get("baseline", {})
            rows.append({
                "shape": r.get("shape"), "reps": r.get("reps"), "pairs": r.get("valid_pairs"),
                "cand_median_us": c.get("median_us"), "cand_p10_p90": [c.get("p10_us"), c.get("p90_us")],
                "base_median_us": bl.get("median_us"), "base_p10_p90": [bl.get("p10_us"), bl.get("p90_us")],
                "median_ratio": r.get("median_ratio"), "ci95": r.get("ci95"), "verdict": r.get("verdict"),
                "reason": r.get("reason"), "flags": r.get("flags"), "cold_first_call_candidate_s": r.get("cold_first_call_candidate_s"),
            })
        summary = {
            "status": "measured",
            "target": tid,
            "selection_rule": "first eligible recovered target in lexicographic opaque ID order",
            "comparator": f"PyTorch eager composite ({an.get('baseline')}) vs custom Triton ({an.get('candidate')}), same stream, same input tensors, both allocate a fresh output per call",
            "measured_quantity": "synchronized CUDA-event time around repeated host-launched calls; includes Python dispatch and launch overhead; not device-only kernel time",
            "kernel_proof": an.get("kernel_proof"),
            "contamination": an.get("contamination"),
            "shapes": rows,
            "verdicts": {str(r["shape"]): r["verdict"] for r in rows},
            "gpu_state_before": records.get("gpu_state_before"),
            "gpu_state_after": records.get("gpu_state_after"),
            "job_identity": {k: v for k, v in ident.items() if k in ("job_id", "job_sha256", "remote_pid", "remote_start_utc", "remote_end_utc", "remote_exit_code")},
            "candidate_sha256": records.get("candidate_sha256"),
        }
        atomic_write_json(run / "results" / "timing_summary.json", summary)
        return {"ok": True, "target": tid, "verdicts": summary["verdicts"]}


def verify_results(run: Path) -> dict:
    run = Path(run)
    r = custodian("verify-results", "--private", str(private_dir_for(run)), "--run", str(run))
    out = {"ok": bool(r.get("ok")) and r.get("_exit") == 0, "problems": r.get("problems")}
    atomic_write_json(run / "checks" / "results_verify.json", out)
    return out


def report(run: Path, rebuild: bool = False) -> dict:
    from rek.evidence import integrity as I
    from rek.evidence.report import build_summary, render_report

    run = Path(run)
    vb = I.verify_bundle(run)
    extras = suffixed_extras(vb)
    others = [f for f in vb["failures"] if not (f["code"] == "MANIFEST_FILE_EXTRA" and f.get("file") in extras) and f["code"] != "ANCHOR_RESULTS_MISMATCH"]
    if extras and not others:
        quarantine_suffixed_outputs(run, extras)
        vb = I.verify_bundle(run)
    blocking = [f for f in vb["failures"] if f["code"] != "ANCHOR_RESULTS_MISMATCH"]
    recovering = False
    if vb["anchors"].get("pending_intent") and vb["chain"]["ok"] and blocking and all(f["code"] == "MANIFEST_MISSING" for f in blocking):
        if I._read_events(run)[-1].get("event_type") == "report":
            blocking = []
            recovering = True
    if blocking:
        raise C.IntegrityError("report refused, bundle already fails verification: " + "; ".join(f"{f['code']}: {f['detail']}" for f in blocking))
    if rebuild and vb["anchors"].get("pinned"):
        raise C.IntegrityError("report --rebuild refused: this run's manifest root is pinned in anchors/pinned.json")
    if recovering:
        return recover_report(run, vb)
    if vb["manifest_status"] == "verified" and not rebuild:
        summary = read_json(run / "summary.json") if (run / "summary.json").exists() else {}
        return {
            "ok": True, "run": rel(run), "already_reported": True, "manifest_root": vb["manifest"]["root"],
            "points": (summary.get("engineering") or {}).get("points"), "grade": summary.get("grade"),
            "replay_embedded": bool(summary.get("replay")),
            "note": "manifest already built and verified; use report --rebuild to regenerate summary and manifest",
        }
    rv = replay(run)
    with RunStore(run) as st:
        if st.state() in ("EVALUATING", "BENCHMARKING"):
            st.set_state("REPORTED")
        verify_results(run)
        record = bind_replay(run, st, rv)
        summary = build_summary(run)
        summary["replay_embedded"] = bool(summary.get("replay"))
        atomic_write_json(run / "summary.json", summary)
        (run / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
        priv = private_dir_for(run)
        rec = st.prepare_event("report", subject="summary.json", rebuild=bool(rebuild), replay_embedded=summary["replay_embedded"], replay_record=record)
        if priv.is_dir():
            plan = intended_manifest(run, rec)
            with tempfile.TemporaryDirectory() as td:
                plan_path = Path(td) / "plan.json"
                plan_path.write_bytes(C.canonical_json(plan))
                rc = custodian("receipt-report-intent", "--private", str(priv), "--run", str(run), "--plan", str(plan_path))
            if rc.get("_exit") != 0 or not rc.get("ok"):
                raise C.IntegrityError(f"report intent receipt refused by the custodian: {rc.get('error') or rc.get('problems')}")
        st.append_event(rec)
        man = st.build_manifest()
    if priv.is_dir():
        rc = custodian("receipt-report", "--private", str(priv), "--run", str(run))
        if rc.get("_exit") != 0 or not rc.get("ok"):
            raise C.IntegrityError(f"report receipt refused by the custodian: {rc.get('error') or rc.get('problems')}")
    return {"ok": True, "run": rel(run), "already_reported": False, "manifest_root": man["root"], "points": summary["engineering"]["points"], "grade": summary["grade"], "replay_embedded": summary["replay_embedded"], "anchored": priv.is_dir() or vb["anchors"].get("pinned", False)}


def intended_manifest(run: Path, rec: dict) -> dict:
    from rek.evidence.integrity import manifest_members, manifest_root

    files = {}
    for rel_name, path in manifest_members(run).items():
        data = path.read_bytes()
        if rel_name == "events.jsonl":
            data += C.canonical_json(rec) + b"\n"
        files[rel_name] = {"sha256": C.sha256_hex(data), "bytes": len(data)}
    return {"run_id": run.name, "files": files, "manifest_root": manifest_root(run.name, files)}


def recover_report(run: Path, vb: dict) -> dict:
    from rek.evidence.integrity import manifest_members, manifest_root

    plan = vb["anchors"].get("pending_plan")
    files = {n: {"sha256": C.sha256_hex(p.read_bytes()), "bytes": p.stat().st_size} for n, p in manifest_members(run).items()}
    if not plan or not plan.get("manifest_root") or manifest_root(run.name, files) != plan["manifest_root"]:
        raise C.IntegrityError("ANCHOR_REPORT_MISMATCH: recovery would not reproduce the manifest recorded in the intent receipt; files changed after the interrupted report")
    man = RunStore(run).build_manifest()
    priv = private_dir_for(run)
    rc = custodian("receipt-report", "--private", str(priv), "--run", str(run))
    if rc.get("_exit") != 0 or not rc.get("ok"):
        raise C.IntegrityError(f"report receipt refused by the custodian: {rc.get('error') or rc.get('problems')}")
    summary = read_json(run / "summary.json")
    return {"ok": True, "run": rel(run), "already_reported": False, "recovered": True, "manifest_root": man["root"], "points": (summary.get("engineering") or {}).get("points"), "grade": summary.get("grade"), "replay_embedded": bool(summary.get("replay")), "anchored": True}


def bind_replay(run: Path, st: RunStore, result: dict) -> str:
    result["saved_by"] = "report"
    path = save_replay(run, result)
    st.event("replay_recorded", subject=path.name, status="ok", evidence_ids=[C.sha256_hex(path.read_bytes())], verdict=result["verdict"])
    return path.name


def save_replay(run: Path, result: dict) -> Path:
    path = run / "replay" / f"verify-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}.json"
    atomic_write_json(path, result)
    return path


def replay(run: Path, verify: bool = True, strict: bool = False, private: Path | None = None) -> dict:
    from rek.backends.cpu import run_cpu_module
    from rek.evidence import integrity as I

    run = Path(run)
    out: dict = {"run": rel(run)}
    vb = I.verify_bundle(run, private)
    chain, manifest, seal = vb["chain"], vb["manifest"], vb["seal"]
    out["chain"] = chain
    out["manifest"] = manifest
    out["seal"] = seal
    out["anchors"] = vb["anchors"]
    failures = list(vb["failures"])
    re_exec = []
    if seal.get("ok") and seal.get("present", True):
        seal_rec = read_json(run / "commitments" / "seal.json")
        cpu_targets = sorted(t for t, a in seal_rec["artifacts"].items() if a.get("cpu"))
        needed = [run / "checks" / "replay_inputs.npz"] + [run / "checks" / f"replay_{t}.npz" for t in cpu_targets]
        absent = [f.name for f in needed if not f.is_file()] if cpu_targets else []
        if absent:
            failures.append(I.failure("REPLAY_VECTORS_MISSING", f"seal lists {len(cpu_targets)} CPU artifacts but replay vectors are absent: {', '.join(absent[:4])}"))
        elif cpu_targets:
            try:
                with np.load(run / "checks" / "replay_inputs.npz") as z:
                    inputs = {k: z[k] for k in z.files}
                for tid in cpu_targets:
                    outs = run_cpu_module(str(S.artifact_path(run, seal_rec["artifacts"][tid]["cpu"])), inputs)
                    with np.load(run / "checks" / f"replay_{tid}.npz") as z:
                        same = all(np.array_equal(outs[k], z[k]) for k in inputs)
                    re_exec.append({"target": tid, "backend": "cpu", "status": "reproduced" if same else "mismatch"})
            except (OSError, ValueError, KeyError, EOFError) as e:
                failures.append(I.failure("REPLAY_EVIDENCE_UNREADABLE", f"stored replay inputs or outputs cannot be loaded: {type(e).__name__}"))
        for tid, art in sorted(seal_rec["artifacts"].items()):
            if art.get("gpu"):
                re_exec.append({"target": tid, "backend": "gpu", "status": "integrity_verified_execution_unavailable", "reason": "GPU replay runs only via bench/validate commands with device access"})
        if cpu_targets and not absent and not failures and sum(1 for r in re_exec if r["backend"] == "cpu") != len(cpu_targets):
            failures.append(I.failure("REPLAY_VECTORS_MISSING", "fewer CPU re-executions than sealed CPU artifacts"))
    out["re_execution"] = re_exec
    mismatches = [r for r in re_exec if r["status"] == "mismatch"]
    out["integrity_failures"] = failures
    out["integrity_ok"] = not failures
    out["manifest_status"] = manifest["status"]
    out["complete"] = not failures and manifest["status"] == "verified"
    if failures:
        out["verdict"] = "INTEGRITY_FAILED"
    elif mismatches:
        out["verdict"] = "REEXECUTION_MISMATCH"
    elif manifest["status"] == "not_built":
        out["verdict"] = "PARTIAL_MANIFEST_NOT_BUILT"
    else:
        out["verdict"] = "VERIFIED"
    if out["verdict"] == "VERIFIED" and vb["anchors"]["status"] == "unanchored":
        out["verdict"] = "VERIFIED_UNANCHORED"
    out["ok"] = out["verdict"] in ("VERIFIED", "VERIFIED_UNANCHORED", "PARTIAL_MANIFEST_NOT_BUILT") and not (strict and out["verdict"] != "VERIFIED")
    out["strict"] = bool(strict)
    out["utc"] = utc_now()
    return out

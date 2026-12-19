"""REK v2 solver driver: fixed diagnostic probes, bounded composition search, active disambiguation, confirmation probes, abstention with counterexamples, and the rek.pred/2 writer."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rek.v2 import ir as IR
from rek.v2 import search as S
from rek.v2.proto import OracleClient2, ProtoError, QueryRejected

PRED_SCHEMA = "rek.pred/2"
SOLVER_VERSION = "rek.solve/2.0"
RESERVE_CONFIRM = 7
MAX_SURVIVORS = 24
MAX_EXTRA_OPS = 3
PARAM_START_LIMIT = 36.0
PARAM_DEADLINE = 42.0
WALL_SOFT = 48.0


def _row(rng: np.random.Generator, kind: int, width: int) -> np.ndarray:
    k = kind % 7
    if k == 0:
        v = rng.normal(0.0, 1.0, width)
    elif k == 1:
        v = rng.uniform(-3.0, 3.0, width)
    elif k == 2:
        v = rng.normal(1.5, 0.7, width)
    elif k == 3:
        v = 0.2 * rng.normal(0.0, 1.0, width)
    elif k == 4:
        v = rng.normal(0.0, 1.0, width)
        v[rng.integers(width)] = 6.0 * (1 if rng.random() < 0.5 else -1)
    elif k == 5:
        v = np.where(np.arange(width) % 2 == 0, 1.0, -1.0) * rng.uniform(0.5, 2.5, width)
    else:
        v = rng.normal(-1.0, 1.2, width)
    return v


def design(seed: int, rows: int, width: int, inputs: tuple[str, ...], scales=None, r_zero: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    x = np.stack([_row(rng, seed + i, width) for i in range(rows)])
    if scales is not None:
        x = x * np.asarray(scales, dtype=np.float64)[:, None]
    d = {"x": x.astype(np.float32)}
    if "r" in inputs:
        r = 0.7 * rng.normal(0.0, 1.0, (rows, width))
        if scales is not None:
            r = r * np.asarray(scales, dtype=np.float64)[:, None]
        d["r"] = (np.zeros((rows, width)) if r_zero else r).astype(np.float32)
    if "w" in inputs:
        d["w"] = (rng.choice([-1.0, 1.0], width, p=[0.25, 0.75]) * rng.uniform(0.4, 1.6, width)).astype(np.float32)
    if "b" in inputs:
        d["b"] = (0.5 * rng.normal(0.0, 1.0, width)).astype(np.float32)
    return d


def f64(d: dict) -> dict:
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def _clip(d: dict) -> dict:
    return {k: np.clip(v, -4000.0, 4000.0).astype(np.float32) for k, v in d.items()}


def confirm_plan(inputs: tuple[str, ...], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = design(seed % 100000 + 11, 4, 97, inputs)
    wide = design(seed % 100000 + 12, 2, 4096, inputs, scales=[1.0, 1e-3])
    large = _clip(design(seed % 100000 + 13, 4, 2048, inputs, scales=[30.0, 300.0, 1000.0, 4.0]))
    narrow = _clip(design(seed % 100000 + 14, 8, 1, inputs, scales=[1e-6, 1e-3, 1.0, 10.0, 100.0, 1000.0, 1.0, 0.1]))
    edge = design(seed % 100000 + 15, 5, 1500, inputs, scales=[1.0, 1.0, 1.0, 1.0, 1e-6])
    edge["x"][0] = (3.0 + 1e-5 * rng.normal(0.0, 1.0, 1500)).astype(np.float32)
    edge["x"][1] = (100.0 + 1e-3 * rng.normal(0.0, 1.0, 1500)).astype(np.float32)
    edge["x"][2] = np.float32(-7.5)
    edge["x"][3] = 0.0
    if "r" in inputs:
        edge["r"][2] = 0.0
        edge["r"][3] = 0.0
    odd = _clip(design(seed % 100000 + 16, 3, 4093, inputs, scales=[1.0, 50.0, 1e-3]))
    spikes = design(seed % 100000 + 17, 4, 1531, inputs, scales=[1.0, 1.0, 1.0, 1.0])
    pos = rng.choice(1531, size=8, replace=False)
    spikes["x"][0, pos[0]] = np.float32(4000.0)
    spikes["x"][0, pos[1]] = np.float32(-3500.0)
    spikes["x"][1] = (np.sign(rng.normal(0.0, 1.0, 1531)) * rng.uniform(2900.0, 4096.0, 1531)).astype(np.float32)
    spikes["x"][2, pos[2:7]] = (np.sign(rng.normal(0.0, 1.0, 5)) * rng.uniform(3000.0, 4096.0, 5)).astype(np.float32)
    spikes["x"][3, pos[7]] = np.float32(4096.0)
    return [base, narrow, edge, wide, large, odd, spikes]


def fixed_plan(inputs: tuple[str, ...], seed: int = 9001) -> dict:
    structure = [design(101, 6, 5, inputs), design(202, 6, 8, inputs), design(303, 6, 13, inputs)]
    eps_probe = design(404, 10, 6, inputs, scales=10.0 ** np.linspace(-5.0, 0.0, 10))
    zero = design(505, 3, 9, inputs)
    zero["x"][0] = 0.0
    zero["x"][1] = 0.75
    zero["x"][2] = -2.0
    if "r" in inputs:
        zero["r"][0] = 0.0
        zero["r"][1] = 0.25
        zero["r"][2] = 0.0
    perm = {k: (v[[4, 0, 2]].copy() if k in ("x", "r") else v.copy()) for k, v in structure[0].items()}
    stress = design(606, 3, 6, inputs)
    stress["x"] = (np.sign(stress["x"]) * (600.0 + 300.0 * np.abs(np.tanh(stress["x"])))).astype(np.float32)
    edge = design(9003, 4, 33, inputs, scales=[1e-6, 1.0, 1.0, 1e-2])
    edge["x"][1] = (1.0 + 1e-3 * np.random.default_rng(9004).normal(0.0, 1.0, 33)).astype(np.float32)
    edge["x"][2] = 0.0
    if "r" in inputs:
        edge["r"][2] = 0.0
    confirm = confirm_plan(inputs, seed)
    pool = []
    for i, (rows, width) in enumerate([(4, 3), (4, 17), (3, 64), (2, 200), (4, 31), (4, 2), (3, 128), (6, 9)]):
        pool.append(design(7000 + i, rows, width, inputs))
        pool.append(design(7100 + i, rows, width, inputs, scales=10.0 ** np.linspace(-4.0, 0.5, rows)))
    pool.append(design(7300, 4, 12, inputs, r_zero=True))
    pool.append(stress)
    return {"stress": stress, "structure": structure, "eps": eps_probe, "zero": zero, "perm": perm, "confirm": confirm, "pool": pool}


@dataclass
class Session:
    client: OracleClient2
    tid: str
    outputs: list[str]
    inputs: tuple[str, ...]
    used: int = 0
    elements: int = 0
    t_first: float | None = None
    log: list = field(default_factory=list)
    widths: set = field(default_factory=set)
    max_abs_x: float = 0.0
    outlier_rows: int = 0

    def envelope(self) -> dict:
        odd = [w for w in self.widths if w & (w - 1)]
        return {"widths": sorted(self.widths), "max_width": max(self.widths, default=0), "max_non_power_of_two_width": max(odd, default=0), "max_abs_x": self.max_abs_x, "outlier_rows": self.outlier_rows, "outlier_rule": "row max |x| >= 1000 * row median |x| and >= 1000", "oracle_abs_bound": 4096.0}

    def _note(self, x) -> None:
        a = np.abs(np.asarray(x, dtype=np.float64))
        self.widths.add(int(a.shape[1]))
        self.max_abs_x = max(self.max_abs_x, float(np.max(a)))
        med, top = np.median(a, axis=1), np.max(a, axis=1)
        self.outlier_rows += int(np.sum((top >= 1000.0) & (top >= 1000.0 * med)))

    def ask(self, d: dict, tag: str) -> dict | None:
        if self.t_first is None:
            self.t_first = time.monotonic()
        self._note(d["x"])
        self.used += 1
        self.elements += sum(int(v.size) for v in d.values())
        try:
            y = self.client.query(self.tid, {k: d[k] for k in self.inputs}, self.outputs)
        except QueryRejected as exc:
            self.log.append({"tag": tag, "result": exc.code})
            if exc.code != "rejected":
                raise
            return None
        self.log.append({"tag": tag, "result": "ok", "shape": list(d["x"].shape)})
        return {k: np.asarray(v, dtype=np.float64) for k, v in y.items()}

    def elapsed(self) -> float:
        return 0.0 if self.t_first is None else time.monotonic() - self.t_first


def _abstain(reason: str, **extra) -> dict:
    return {"status": "abstained", "reason": reason, **extra}


def _same(a: np.ndarray, b: np.ndarray) -> float:
    return S.norm_err(a, b)


def _pairwise_separation(cands: list[S.Candidate], d: dict) -> tuple[int, list[np.ndarray]]:
    preds = [S.predict(c, f64(d)) for c in cands]
    n = 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            if _distinct(preds[i], preds[j]):
                n += 1
    return n, preds


def _distinct(a: np.ndarray, b: np.ndarray) -> bool:
    with np.errstate(all="ignore"):
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return bool(np.any(np.isfinite(a) != np.isfinite(b)))
        return bool(np.max(np.abs(a - b) / (2.0 * (S.ATOL + S.RTOL * np.abs(a)))) > 1.0)


def _canon_text(c: S.Candidate, residual) -> str:
    g, roots = S.to_graph(c, residual)
    return IR.expression_text(g, roots)


def _ops(c: S.Candidate, residual) -> int:
    g, roots = S.to_graph(c, residual)
    return IR.op_count(g, roots.values())


def solve_target(client: OracleClient2, tid: str, caps: S.Caps | None = None) -> dict:
    caps = caps or S.Caps()
    t0 = time.monotonic()
    try:
        contract = client.describe(tid)
    except QueryRejected as exc:
        return _abstain("describe_" + exc.code) | {"target_id": tid, "queries_used": 0, "elements_used": 0, "solver_seconds": round(time.monotonic() - t0, 3), "query_log": []}
    except Exception as exc:
        return _abstain("invalid_response", detail=type(exc).__name__ + ": " + str(exc)[:80]) | {"target_id": tid, "queries_used": 0, "elements_used": 0, "solver_seconds": round(time.monotonic() - t0, 3), "query_log": []}
    inputs = tuple(n for n in ("x", "r", "w", "b") if n in contract["inputs"])
    outputs = list(contract["outputs"])
    sess = Session(client, tid, outputs, inputs)
    seed = int.from_bytes(os.urandom(4), "big")
    plan = fixed_plan(inputs, seed)
    obs: list[S.Obs] = []
    try:
        result = _run(sess, plan, obs, caps)
    except QueryRejected as exc:
        result = _abstain("oracle_" + exc.code)
    except ProtoError as exc:
        result = _abstain("invalid_response", detail=str(exc)[:80])
    except Exception as exc:
        result = _abstain("internal_error", detail=type(exc).__name__ + ": " + str(exc)[:80])
    result.update({"target_id": tid, "queries_used": sess.used, "elements_used": sess.elements, "solver_seconds": round(time.monotonic() - t0, 3), "inputs": list(inputs), "outputs": outputs, "query_log": sess.log, "confirm_seed": seed, "probed_envelope": sess.envelope()})
    return result


def _run(sess: Session, plan: dict, obs: list[S.Obs], caps: S.Caps) -> dict:
    ys = []
    for i, d in enumerate(plan["structure"]):
        y = sess.ask(d, f"structure{i}")
        if y is None:
            return _abstain("structure_probe_rejected")
        ys.append(y)
        obs.append(S.Obs(f64(d), y, f"structure{i}"))
    yr = sess.ask(plan["structure"][1], "repeat")
    if yr is None or any(_same(yr[k], ys[1][k]) > 1.0 for k in sess.outputs):
        return _abstain("nondeterministic", counterexample={"probe": "repeat", "detail": None if yr is None else S.worst(yr["out"], ys[1]["out"])})
    yp = sess.ask(plan["perm"], "row_subset_permutation")
    want = ys[0]["out"][[4, 0, 2]]
    if yp is None or _same(yp["out"], want) > 1.0:
        return _abstain("cross_row_dependence", counterexample={"probe": "row_subset_permutation", "detail": None if yp is None else S.worst(yp["out"], want)})
    ye = sess.ask(plan["eps"], "eps_scales")
    if ye is not None:
        obs.append(S.Obs(f64(plan["eps"]), ye, "eps_scales"))
    yz = sess.ask(plan["zero"], "zero_constant")
    obs.append(S.Obs(f64(plan["zero"]), yz, "zero_constant"))

    residual = None
    if "residual" in sess.outputs:
        for t in S.roots_for(sess.inputs):
            if all(o.outputs is None or S.norm_err(np.broadcast_to(S.ev(t, o.inputs, 0.0, {}), o.inputs["x"].shape), o.outputs["residual"]) <= 1.0 for o in obs):
                residual = t
                break
        if residual is None:
            return _abstain("residual_output_not_in_grammar")

    y_struct = np.concatenate([o.outputs["out"].ravel() for o in obs[:3]])
    en = S.Enumerator(sess.inputs, [o.inputs for o in obs[:3]], y_struct, caps, stress=f64(plan["stress"]))
    shortlist, stats = en.run()
    search = {"stats": stats}
    survivors: list[S.Candidate] = []
    best_fail: S.Candidate | None = None
    fit_t0 = time.monotonic()
    first_ops = None
    for c in shortlist:
        c_ops = S.tree_ops(c.tree) + S.epi_ops(c.epi)
        if first_ops is not None and (c_ops > first_ops + MAX_EXTRA_OPS or len(survivors) >= MAX_SURVIVORS):
            search["fit_stopped_early"] = True
            break
        S.fit(c, obs)
        if c.score <= 1.0 and _valid(c, residual, sess.inputs):
            survivors.append(c)
            if first_ops is None:
                first_ops = c_ops
        elif best_fail is None or c.score < best_fail.score:
            best_fail = c
        if sess.elapsed() > WALL_SOFT * 0.6:
            search["fit_truncated"] = True
            break
    search["fit_seconds"] = round(time.monotonic() - fit_t0, 3)
    search["shortlist"] = len(shortlist)
    if not survivors and sess.elapsed() < PARAM_START_LIMIT:
        from rek.v2.param import fallback

        survivors, pstats = fallback(sess.inputs, obs, time.monotonic() + max(0.0, PARAM_DEADLINE - sess.elapsed()))
        survivors = [c for c in survivors if _valid(c, residual, sess.inputs)]
        search.update(pstats)
    if not survivors:
        ce = None
        if best_fail is not None:
            ce = {"closest": _canon_text(best_fail, residual), "norm_error": best_fail.score}
        return _abstain("no_in_grammar_fit", counterexample=ce, search=search)
    survivors = _dedupe(survivors, residual)
    pool = list(plan["pool"])
    rejected = []
    while True:
        classes = _classes(survivors, pool)
        if len(classes) == 1:
            break
        if sess.used >= 24 - RESERVE_CONFIRM or sess.elapsed() > WALL_SOFT:
            return _abstain("ambiguous", alternatives=[_canon_text(c, residual) for c in survivors[:8]], search=search)
        scored = [(_pairwise_separation(survivors, d)[0], -int(d["x"].size), -k) for k, d in enumerate(pool)]
        best = max(range(len(pool)), key=lambda k: scored[k])
        if scored[best][0] == 0:
            break
        d = pool.pop(best)
        y = sess.ask(d, "active")
        obs.append(S.Obs(f64(d), y, "active"))
        keep = []
        for c in survivors:
            S.fit(c, obs)
            (keep if c.score <= 1.0 else rejected).append(c)
        survivors = keep
        if not survivors:
            return _abstain("no_in_grammar_fit_after_active", search=search, rejected=[_canon_text(c, residual) for c in rejected[:8]])
    classes = _classes(survivors, pool)
    if len(classes) > 1:
        return _abstain("ambiguous", alternatives=[_canon_text(c, residual) for c in survivors[:8]], search=search)
    members = sorted(classes[0], key=lambda c: (_ops(c, residual), _canon_text(c, residual)))
    chosen = members[0]
    seen_confirm: list[tuple[dict, dict | None]] = []
    for i, d in enumerate(plan["confirm"]):
        y = sess.ask(d, f"confirm{i}")
        seen_confirm.append((d, y))
        bad = _confirm_failure(chosen, residual, d, y)
        if bad is not None and getattr(chosen, "unsnapped", None):
            for k, v in chosen.unsnapped.items():
                setattr(chosen, k, v)
            chosen.unsnapped = None
            bad = next((b for b in (_confirm_failure(chosen, residual, dd, yy) for dd, yy in seen_confirm) if b is not None), None)
        if bad is not None:
            return _abstain("confirmation_failed", counterexample={"probe": f"confirm{i}", "detail": bad, "candidate": _canon_text(chosen, residual)}, search=search)
    g, roots = S.to_graph(chosen, residual)
    IR.validate(g, roots, sess.inputs)
    doc = IR.to_json(g, roots, sess.inputs)
    return {
        "status": "identified",
        "expression": IR.expression_text(g, roots),
        "ir": doc,
        "ir_digest": IR.ir_digest(doc),
        "eps_interval": S.eps_interval(chosen, obs),
        "equivalence_class": [_canon_text(c, residual) for c in members[:8]],
        "rejected_alternatives": [_canon_text(c, residual) for c in rejected[:8]],
        "fit_norm_error": chosen.score,
        "search": search,
    }


def _f32(v):
    with np.errstate(all="ignore"):
        return np.asarray(v, dtype=np.float64).astype(np.float32).astype(np.float64)


def _confirm_failure(c: S.Candidate, residual, d: dict, y: dict | None):
    p = _f32(S.predict(c, f64(d)))
    if y is None:
        return None if not np.all(np.isfinite(p)) else "oracle rejected a probe the candidate answers"
    if S.norm_err(p, y["out"]) > 1.0:
        return S.worst(p, y["out"])
    if residual is not None:
        pr = _f32(np.broadcast_to(S.ev(residual, f64(d), 0.0, {}), d["x"].shape))
        if S.norm_err(pr, y["residual"]) > 1.0:
            return S.worst(pr, y["residual"])
    return None


def _valid(c: S.Candidate, residual, inputs) -> bool:
    try:
        g, roots = S.to_graph(c, residual)
        IR.validate(g, roots, inputs)
        return True
    except (IR.IRError, TypeError, ValueError):
        return False


def _dedupe(cands: list[S.Candidate], residual) -> list[S.Candidate]:
    seen: dict[str, S.Candidate] = {}
    for c in cands:
        k = _canon_text(c, residual)
        if k not in seen or c.score < seen[k].score:
            seen[k] = c
    return list(seen.values())


def _classes(cands: list[S.Candidate], pool: list[dict]) -> list[list[S.Candidate]]:
    preds = [[S.predict(c, f64(d)) for d in pool] for c in cands]
    classes: list[list[int]] = []
    for i in range(len(cands)):
        for cl in classes:
            j = cl[0]
            if not any(_distinct(preds[i][k], preds[j][k]) for k in range(len(pool))):
                cl.append(i)
                break
        else:
            classes.append([i])
    return [[cands[i] for i in cl] for cl in classes]


_SAFE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,100}$")


def file_stem(tid: str) -> str:
    return tid if _SAFE.match(tid) and not tid.endswith(".json") else "t_" + hashlib.sha256(tid.encode()).hexdigest()[:16]


def evidence_dir(out_dir: Path) -> Path:
    return Path(str(out_dir).rstrip("/") + "-evidence")


def write_prediction(out_dir: Path, res: dict) -> dict:
    from rek.v2.emit_cpu import render_cpu

    out_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = evidence_dir(out_dir)
    ev_dir.mkdir(parents=True, exist_ok=True)
    tid = res["target_id"]
    stem = file_stem(tid)
    module = None
    if res["status"] == "identified":
        g, roots, inputs = IR.from_json(res["ir"])
        src = render_cpu(g, roots, inputs)
        module = f"{stem}.py"
        (out_dir / module).write_bytes(src)
    pred = {"target_id": tid, "status": res["status"], "expression": res.get("expression"), "cpu_module": module, "queries_used": res["queries_used"]}
    (out_dir / f"{stem}.json").write_text(json.dumps(pred, sort_keys=True, indent=1) + "\n")
    evidence = {k: v for k, v in res.items() if k != "query_log"} | {"schema": PRED_SCHEMA, "solver": SOLVER_VERSION, "query_log": res.get("query_log")}
    (ev_dir / f"{stem}.evidence.json").write_text(json.dumps(evidence, sort_keys=True, default=_jsonable, indent=1) + "\n")
    return pred


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def solve_all(worker_cmd: list[str], out_dir: Path, targets: list[str] | None = None, caps: S.Caps | None = None, cwd=None, timeout: float | None = None) -> dict:
    out_dir = Path(out_dir).resolve()
    preds = []
    errors = []
    client = OracleClient2(worker_cmd, cwd=cwd, **({} if timeout is None else {"timeout": timeout}))
    try:
        ids = targets or client.list_targets()
        for tid in ids:
            try:
                res = solve_target(client, tid, caps)
            except Exception as exc:
                res = _abstain("internal_error", detail=type(exc).__name__ + ": " + str(exc)[:80]) | {"target_id": tid, "queries_used": 0, "elements_used": 0, "query_log": []}
            try:
                preds.append((write_prediction(out_dir, res), res))
            except Exception as exc:
                errors.append({"target_id": tid, "error": type(exc).__name__})
                res = {"target_id": tid, "status": "abstained", "reason": "write_error", "queries_used": res.get("queries_used", 0), "query_log": []}
                preds.append((write_prediction(out_dir, res), res))
    except Exception as exc:
        errors.append({"target_id": None, "error": type(exc).__name__ + ": " + str(exc)[:80]})
    finally:
        try:
            client.close()
        except Exception:
            pass
    summary = {
        "schema": PRED_SCHEMA,
        "solver": SOLVER_VERSION,
        "targets": len(preds),
        "identified": sum(1 for p, _ in preds if p["status"] == "identified"),
        "abstained": sum(1 for p, _ in preds if p["status"] == "abstained"),
        "queries_total": sum(p["queries_used"] for p, _ in preds),
        "worker_restarts": client.restarts,
        "errors": errors,
        "per_target": [{"target_id": p["target_id"], "status": p["status"], "queries_used": p["queries_used"], "reason": r.get("reason"), "expression": p["expression"], "seconds": r.get("solver_seconds")} for p, r in preds],
    }
    evidence_dir(out_dir).mkdir(parents=True, exist_ok=True)
    (evidence_dir(out_dir) / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=1) + "\n")
    return summary

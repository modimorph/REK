"""Parametric fallback search for REK v2: chains with fitted inner constants (affine or cubic roots, outer affine) fitted by Levenberg-Marquardt on tolerance-normalized residuals."""
from __future__ import annotations

import math
import time

import numpy as np

from rek.v2 import ir as IR
from rek.v2 import search as S

P = [("p", k) for k in range(4)]
LM_SCREEN_ITERS = 10
LM_FULL_ITERS = 40


def _roots(inputs: tuple[str, ...]) -> list[tuple[tuple, list[float]]]:
    bases = [S.X("x")] + ([("add", S.X("x"), S.X("r"))] if "r" in inputs else [])
    out = []
    for base in bases:
        out.append((("add", ("mul", base, P[0]), P[1]), [1.0, 0.0]))
        out.append((("mul", ("add", base, ("mul", ("mul", ("square", base), base), P[1])), P[0]), [1.0, 0.04]))
    return out


def _stage_fns(inputs: tuple[str, ...]):
    return [(name, fn) for name, fn in S.stages_for(inputs) if not S.contains_eps(fn(S.X("x")))]


def _second_fns(inputs: tuple[str, ...]):
    keep = set(IR.UNARY) | {"gate_sigmoid", "gate_tanh", "gate_erf", "gate_abs", "center_mean", "div_sum", "mul_w", "add_b", "mul_x", "add_x"}
    return [(n, f) for n, f in _stage_fns(inputs) if n in keep]


def templates(inputs: tuple[str, ...]):
    stages = _stage_fns(inputs)
    second = _second_fns(inputs)
    outers = [("plain", None, w, b) for w, b in S._wb_options(inputs) if w != "1pw"]
    for root, init in _roots(inputs):
        for _, f1 in stages:
            t1 = f1(root)
            for epi in outers:
                yield t1, epi, init
                yield ("add", ("mul", t1, P[2]), P[3]), epi, init + [1.0, 0.0]
    for root, init in _roots(inputs)[:2]:
        for _, f1 in stages:
            for _, f2 in second:
                yield f2(f1(root)), ("plain", None, "1", "0"), init
                yield ("add", ("mul", f2(f1(root)), P[2]), P[3]), ("plain", None, "1", "0"), init + [1.0, 0.0]


def _residuals(c: S.Candidate, obs: list[S.Obs]) -> np.ndarray:
    parts = []
    for o in obs:
        if o.outputs is None:
            continue
        y = o.outputs["out"]
        p = S.predict(c, o.inputs)
        m = np.isfinite(y)
        r = (p[m] - y[m]) / (S.ATOL + S.RTOL * np.abs(y[m]))
        parts.append(r)
    r = np.concatenate(parts) if parts else np.zeros(1)
    return np.where(np.isfinite(r), r, 1e12)


def lm(c: S.Candidate, obs: list[S.Obs], iters: int) -> float:
    p = np.array(c.params, dtype=np.float64)
    c.params = list(p)
    r = _residuals(c, obs)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((r.size, p.size))
        for k in range(p.size):
            h = 1e-7 * max(1.0, abs(p[k]))
            q = p.copy()
            q[k] += h
            c.params = list(q)
            J[:, k] = (_residuals(c, obs) - r) / h
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(6):
            try:
                step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            q = p + step
            c.params = list(q)
            r2 = _residuals(c, obs)
            cost2 = float(r2 @ r2)
            if np.isfinite(cost2) and cost2 < cost:
                p, r, cost = q, r2, cost2
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 10.0
        if not improved or cost < 1e-18:
            break
    c.params = [float(v) for v in p]
    return float(np.max(np.abs(r))) if r.size else math.inf


def refit(c: S.Candidate, obs: list[S.Obs]) -> S.Candidate:
    lm(c, obs, LM_FULL_ITERS)
    c.score = S._obs_error(c, obs)
    return c


def fallback(inputs: tuple[str, ...], obs: list[S.Obs], deadline: float, structure: int = 3) -> tuple[list[S.Candidate], dict]:
    t0 = time.monotonic()
    screen_obs = [o for o in obs[:structure] if o.outputs is not None]
    allowed = [S.LOOSE_ATOL + S.LOOSE_RTOL * np.abs(o.outputs["out"]) for o in screen_obs]
    survivors: list[S.Candidate] = []
    tried = 0
    seen: set = set()
    for tree, epi, init in templates(inputs):
        if time.monotonic() > deadline or len(survivors) >= 6:
            break
        if (tree, epi) in seen:
            continue
        seen.add((tree, epi))
        tried += 1
        c = S.Candidate(tree, epi, params=list(init))
        lm(c, screen_obs, LM_SCREEN_ITERS)
        ok = True
        for o, allow in zip(screen_obs, allowed):
            pr = S.predict(c, o.inputs)
            with np.errstate(all="ignore"):
                if not np.all(np.abs(pr - o.outputs["out"]) <= allow):
                    ok = False
                    break
        if not ok:
            continue
        refit(c, obs)
        if c.score <= 1.0:
            survivors.append(c)
    return survivors, {"param_templates_tried": tried, "param_seconds": round(time.monotonic() - t0, 3), "param_survivors": len(survivors)}

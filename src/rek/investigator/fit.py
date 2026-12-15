"""Per-family fitting (SPEC 9.3): stable inversion with a robust median, a bounded log-epsilon sweep with local refinement, and a feasible-interval estimate under the fit tolerance."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from rek.contracts import EPS_MAX, EPS_MIN, NORM_FAMILIES, TOLERANCES

from . import models

SWEEP_POINTS = 65
REFINE_STEPS = 32
BOUNDARY_STEPS = 48
DENSE_POINTS = 1025
GRID_EPS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
LOG_MIN, LOG_MAX = math.log(EPS_MIN), math.log(EPS_MAX)
INV_MIN_ABS_Y = 1e-3
INV_MAX_COND = 100.0


@dataclass
class FitResult:
    family: str
    ok: bool
    objective: float
    estimate: float | None = None
    lo: float | None = None
    hi: float | None = None
    inversion_estimate: float | None = None
    method: str = ""
    counterexample: dict = field(default_factory=dict)

    @property
    def spread(self) -> float:
        if self.lo is None or self.hi is None or self.estimate is None:
            return 0.0
        return (self.hi - self.lo) / self.estimate

    def to_json(self) -> dict:
        return {
            "family": self.family,
            "fits": self.ok,
            "max_norm_error": float(self.objective),
            "estimate": self.estimate,
            "interval": None if self.lo is None else [self.lo, self.hi],
            "relative_spread": float(self.spread),
            "inversion_estimate": self.inversion_estimate,
            "method": self.method,
            "counterexample": self.counterexample,
        }


class Stacked:
    def __init__(self, family: str, obs: list[tuple[np.ndarray, np.ndarray]]):
        atol, rtol = TOLERANCES["fit"]
        self.family = family
        ys, nums, stats, preds, where = [], [], [], [], []
        for k, (x, y) in enumerate(obs):
            rows, cols = np.indices(x.shape)
            where.append(np.stack([np.full(x.size, k), rows.ravel(), cols.ravel()], axis=1))
            ys.append(models.as64(y).ravel())
            if family in NORM_FAMILIES:
                n, s = models.norm_parts(family, x)
                nums.append(n.ravel())
                stats.append(np.ascontiguousarray(s).ravel())
            else:
                preds.append(models.round32(models.predict64(family, x)).ravel())
        self.where = np.concatenate(where) if where else np.zeros((0, 3), dtype=np.int64)
        self.y = np.concatenate(ys) if ys else np.zeros(0)
        self.tol = atol + rtol * np.abs(self.y)
        self.num = np.concatenate(nums) if nums else None
        self.stat = np.concatenate(stats) if stats else None
        self.pred = np.concatenate(preds) if preds else None

    def ratios(self, eps: float | None) -> np.ndarray:
        if self.family in NORM_FAMILIES:
            p = models.round32(models.norm_from_parts(self.family, self.num, self.stat, float(eps)))
        else:
            p = self.pred
        return np.abs(p - self.y) / self.tol

    def objective_many(self, eps_values: np.ndarray) -> np.ndarray:
        eps_values = np.asarray(eps_values, dtype=np.float64)
        out = np.empty(eps_values.size)
        chunk = max(1, 400000 // max(1, self.y.size))
        for i in range(0, eps_values.size, chunk):
            e = eps_values[i:i + chunk, None]
            p = models.round32(models.norm_from_parts(self.family, self.num[None, :], self.stat[None, :], e))
            out[i:i + chunk] = np.max(np.abs(p - self.y[None, :]) / self.tol[None, :], axis=1) if self.y.size else 0.0
        return out

    def objective(self, eps: float | None) -> float:
        r = self.ratios(eps)
        return float(r.max()) if r.size else 0.0

    def counterexample(self, eps: float | None) -> dict:
        r = self.ratios(eps)
        if not r.size:
            return {}
        i = int(np.argmax(r))
        if self.family in NORM_FAMILIES:
            pred = float(models.round32(models.norm_from_parts(self.family, self.num[i], self.stat[i], float(eps))))
        else:
            pred = float(self.pred[i])
        k, row, col = (int(v) for v in self.where[i])
        return {"observation": k, "row": row, "col": col, "predicted": pred, "observed": float(self.y[i]),
                "norm_error": float(r[i]), "epsilon": None if eps is None else float(eps)}


def inversion_estimates(family: str, obs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    vals = []
    for x, y in obs:
        num, stat = models.norm_parts(family, x)
        y64 = models.as64(y)
        mask = (np.abs(y64) > INV_MIN_ABS_Y) & (np.abs(num) > 0)
        if not np.any(mask):
            continue
        r = num[mask] / y64[mask]
        s = stat[mask]
        if family == "rms_out":
            e = r - s
        else:
            e = r * r - s
        good = (e > 0) & (s < INV_MAX_COND * np.maximum(e, 1e-300))
        vals.append(e[good])
    return np.concatenate(vals) if vals else np.zeros(0)


def _golden(f, a: float, b: float, steps: int) -> tuple[float, float]:
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    best = (fc, c) if fc <= fd else (fd, d)
    for _ in range(steps):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
        best = min(best, (fc, c), (fd, d))
    return best[1], best[0]


def _boundary(f, inside: float, outside: float, steps: int) -> float:
    for _ in range(steps):
        mid = 0.5 * (inside + outside)
        if f(mid) <= 1.0:
            inside = mid
        else:
            outside = mid
    return inside


def fit_family(family: str, obs: list[tuple[np.ndarray, np.ndarray]], mode: str = "continuous") -> FitResult:
    data = Stacked(family, obs)
    if family not in NORM_FAMILIES:
        obj = data.objective(None)
        res = FitResult(family, obj <= 1.0, obj, method="parameter_free")
        if not res.ok:
            res.counterexample = data.counterexample(None)
        return res
    if mode == "grid":
        grid = np.array(GRID_EPS)
        objs = data.objective_many(grid)
        i = int(np.argmin(objs))
        best = float(grid[i])
        res = FitResult(family, bool(objs[i] <= 1.0), float(objs[i]), method="coarse_grid_5")
        if res.ok:
            res.estimate, res.lo, res.hi = best, best, best
        else:
            res.counterexample = data.counterexample(best)
        return res
    return _fit_continuous(family, obs, data)


def _fit_continuous(family: str, obs, data: Stacked) -> FitResult:
    def f(t: float) -> float:
        return data.objective(math.exp(t))

    inv = inversion_estimates(family, obs)
    e0 = float(np.median(inv)) if inv.size else None
    ts = np.linspace(LOG_MIN, LOG_MAX, SWEEP_POINTS)
    objs = data.objective_many(np.exp(ts))
    cands: list[tuple[float, float]] = [(float(objs[i]), float(ts[i])) for i in range(ts.size)]
    order = np.argsort(objs, kind="stable")
    minima = [i for i in range(ts.size)
              if (i == 0 or objs[i] <= objs[i - 1]) and (i == ts.size - 1 or objs[i] <= objs[i + 1])]
    plausible = sorted(set(minima[:8]) | {int(order[0])} | {i for i in minima if objs[i] <= 1.0})
    for i in plausible:
        a, b = ts[max(0, i - 1)], ts[min(ts.size - 1, i + 1)]
        t, v = _golden(f, float(a), float(b), REFINE_STEPS)
        cands.append((v, t))
    if e0 is not None and EPS_MIN <= e0 <= EPS_MAX:
        t0 = math.log(e0)
        cands.append((f(t0), t0))
        a, b = max(LOG_MIN, t0 - 0.5), min(LOG_MAX, t0 + 0.5)
        t, v = _golden(f, a, b, REFINE_STEPS)
        cands.append((v, t))
    for t in (LOG_MIN, LOG_MAX):
        cands.append((f(t), t))
    best_v, best_t = min(cands)
    method = "inversion_median+sweep65+refine32"
    if 1.0 < best_v < 4.0:
        dense = np.linspace(LOG_MIN, LOG_MAX, DENSE_POINTS)
        dobjs = data.objective_many(np.exp(dense))
        j = int(np.argmin(dobjs))
        if dobjs[j] < best_v:
            best_v, best_t = float(dobjs[j]), float(dense[j])
        method += "+dense1025"
    res = FitResult(family, best_v <= 1.0, float(best_v), inversion_estimate=e0, method=method)
    if not res.ok:
        res.counterexample = data.counterexample(math.exp(best_t))
        res.estimate = math.exp(best_t)
        return res
    lo_t = LOG_MIN if f(LOG_MIN) <= 1.0 else _boundary(f, best_t, LOG_MIN, BOUNDARY_STEPS)
    hi_t = LOG_MAX if f(LOG_MAX) <= 1.0 else _boundary(f, best_t, LOG_MAX, BOUNDARY_STEPS)
    mid_t = 0.5 * (lo_t + hi_t)
    est_t = mid_t if f(mid_t) <= 1.0 else best_t
    res.lo, res.hi = math.exp(lo_t), math.exp(hi_t)
    res.estimate = min(EPS_MAX, max(EPS_MIN, math.exp(est_t)))
    return res


def check_fit(family: str, obs, eps: float | None) -> tuple[bool, float, dict]:
    data = Stacked(family, obs)
    obj = data.objective(eps)
    return obj <= 1.0, obj, ({} if obj <= 1.0 else data.counterexample(eps))

"""Black-box identifier for attention semantics: designed probes recover scale, causal alignment, window, empty-row rule, head map and softcap, or abstain with a counterexample."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass, field

import numpy as np

from .emit_numpy import load_numpy_module
from .spec import AttnSpec, default_scale, head_map_label

MOMENT_COLUMNS = 4
WEIGHT_SUM_TOL = 1e-4
CODE_TOL = 2e-3
LOGIT_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0)
SMALL_Y = (0.03, 0.06, 0.1, 0.15, 0.2, 0.3)
LONG_BOTTOM_RIGHT_LK = 8192
LONG_TOP_LEFT_LQ = 8192
VERIFY_CALLS = 6
VERIFY_GAINS = (1.0, 3.0, 6.0)
DEFAULT_MAX_LEN = 512
VERIFY_TOL = 1e-4
LOGIT_ROUNDING = 4e-6
TOP_LOGIT = 240.0
TOP_GAPS = (0.7071, 1.3183, 2.2361, 2.9417, 3.6056)
TOP_TOL_ABS = 2e-3
SCALE_PROBES = ("scale_small", "softcap_sweep", "softcap_sweep_flip", "logit_top")


class Abstain(Exception):
    def __init__(self, reason: str, counterexample: dict):
        super().__init__(reason)
        self.reason = reason
        self.counterexample = counterexample


class BudgetExceeded(Exception):
    pass


@dataclass
class Result:
    status: str
    spec: AttnSpec | None
    classes: dict
    queries: int
    probes: list
    reason: str = ""
    counterexample: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "spec": None if self.spec is None else self.spec.to_dict(),
            "classes": self.classes,
            "queries": self.queries,
            "probes": self.probes,
            "reason": self.reason,
            "counterexample": self.counterexample,
        }


class Oracle:
    def __init__(self, attn, heads_q, heads_kv, head_dim, budget, max_elements=None):
        self.attn = attn
        self.heads_q = heads_q
        self.heads_kv = heads_kv
        self.head_dim = head_dim
        self.budget = budget
        self.max_elements = max_elements
        self.elements = 0
        self.log = []

    def elements_for(self, lq, lk):
        return self.heads_q * lq * self.head_dim + 2 * self.heads_kv * lk * self.head_dim

    def elements_left(self):
        return None if self.max_elements is None else self.max_elements - self.elements

    def __call__(self, name, why, q, k, v):
        if len(self.log) >= self.budget:
            raise BudgetExceeded(f"query budget {self.budget} spent before probe {name}")
        q, k, v = (np.ascontiguousarray(x, dtype=np.float32) for x in (q, k, v))
        size = int(q.size + k.size + v.size)
        if self.max_elements is not None and self.elements + size > self.max_elements:
            raise BudgetExceeded(f"element budget {self.max_elements} spent before probe {name}")
        self.log.append({"probe": name, "why": why, "lq": int(q.shape[1]), "lk": int(k.shape[1])})
        self.elements += size
        try:
            out = self.attn(q.copy(), k.copy(), v.copy())
        except Exception as exc:
            code = getattr(exc, "code", "")
            if code == "budget_exhausted":
                raise BudgetExceeded(f"target reported budget_exhausted at probe {name}")
            raise Abstain(f"target raised on a family input ({type(exc).__name__}{': ' + code if code else ''})",
                          {"probe": name, "error": repr(exc)[:200]})
        out = np.asarray(out)
        if out.shape != (q.shape[0], q.shape[1], v.shape[2]):
            raise Abstain("output shape outside the family", {"probe": name, "shape": list(out.shape)})
        return out.astype(np.float64)


def _positions(lk):
    return (np.arange(lk, dtype=np.float64) + 0.5) / lk - 0.5


def _head_codes(heads_kv, width):
    rng = np.random.default_rng(97)
    codes = rng.uniform(0.5, 1.5, size=(heads_kv, width))
    codes *= np.sign(rng.standard_normal((heads_kv, width)))
    return codes


def _mask_probe_inputs(oracle, lq, lk):
    d = oracle.head_dim
    q = np.zeros((oracle.heads_q, lq, d))
    k = np.random.default_rng(lq * 7919 + lk).standard_normal((oracle.heads_kv, lk, d))
    x = _positions(lk)
    v = np.zeros((oracle.heads_kv, lk, d))
    v[:, :, 0] = 1.0
    v[:, :, 1] = x
    v[:, :, 2] = x ** 2
    v[:, :, 3] = x ** 3
    codes = _head_codes(oracle.heads_kv, d - MOMENT_COLUMNS)
    v[:, :, MOMENT_COLUMNS:] = codes[:, None, :]
    return q, k, v, codes


_PREFIX_CACHE = {}


def _prefix_moments(lk):
    if lk not in _PREFIX_CACHE:
        x = _positions(lk)
        _PREFIX_CACHE[lk] = np.concatenate([np.zeros((1, 3)), np.cumsum(np.stack([x, x ** 2, x ** 3], 1), 0)])
    return _PREFIX_CACHE[lk]


def _moments_of_range(a, b, lk):
    pre = _prefix_moments(lk)
    return (pre[b + 1] - pre[a]) / (b - a + 1)


def _range_tolerance(lk):
    return np.array([0.2 / lk, 2e-5 + 0.4 / (lk * lk), 2e-5 + 0.4 / (lk * lk)])


def _summarise_row(row):
    if np.all(np.isnan(row)):
        return ("nan",)
    if np.any(np.isnan(row)):
        return ("bad", "partial NaN row")
    if np.all(row == 0.0):
        return ("zero",)
    if abs(row[0] - 1.0) > WEIGHT_SUM_TOL:
        return ("bad", f"weights sum to {row[0]:.6g}, not 1")
    return ("vals", float(row[1]), float(row[2]), float(row[3]))


def _row_matches(row, a, b, lk):
    if row[0] != "vals":
        return False
    got = np.array(row[1:4])
    return bool(np.all(np.abs(got - _moments_of_range(a, b, lk)) <= _range_tolerance(lk)))


def _centre_index(row, lk):
    return (row[1] + 0.5) * lk - 0.5


def _decode_heads(out, codes, rows_ok):
    mapping = []
    for h in range(out.shape[0]):
        seen = set()
        for i in np.flatnonzero(rows_ok):
            got = out[h, i, MOMENT_COLUMNS:]
            dist = np.max(np.abs(codes - got[None, :]), axis=1)
            g = int(np.argmin(dist))
            if dist[g] > CODE_TOL:
                raise Abstain("value-head codes not reproduced (cross-head contamination or value precision loss)",
                              {"probe": "mask", "q_head": h, "row": int(i), "max_code_error": float(dist[g])})
            seen.add(g)
        if len(seen) != 1:
            raise Abstain("query head reads different kv heads on different rows",
                          {"q_head": h, "kv_heads": sorted(seen)})
        mapping.append(seen.pop())
    return tuple(mapping)


class MaskObservation:
    def __init__(self, lq, lk, rows):
        self.lq = lq
        self.lk = lk
        self.rows = rows


def _last_key(causal, i, lq, lk):
    return i + (lk - lq if causal == "bottom_right" else 0)


def _predicted_range(causal, window, i, lq, lk):
    if causal == "none":
        return (0, lk - 1)
    last = _last_key(causal, i, lq, lk)
    first = 0 if window is None else max(0, last - window + 1)
    last = min(last, lk - 1)
    if first > last:
        return None
    return (first, last)


def _first_mismatch(causal, window, observations):
    modes = set()
    for obs in observations:
        for i, row in enumerate(obs.rows):
            pred = _predicted_range(causal, window, i, obs.lq, obs.lk)
            if pred is None:
                if row[0] == "vals":
                    if not _row_matches(row, 0, obs.lk - 1, obs.lk):
                        return None, (obs, i, "expected an empty row")
                    modes.add("uniform")
                else:
                    modes.add(row[0])
            elif not _row_matches(row, pred[0], pred[1], obs.lk):
                return None, (obs, i, f"expected keys {pred[0]}..{pred[1]}")
    if len(modes) > 1:
        return None, (observations[-1], -1, f"empty rows disagree: {sorted(modes)}")
    return modes, None


def _window_candidates(observations):
    cands = set()
    for obs in observations:
        for i, row in enumerate(obs.rows):
            if row[0] != "vals":
                continue
            centre = _centre_index(row, obs.lk)
            for causal in ("top_left", "bottom_right"):
                last = _last_key(causal, i, obs.lq, obs.lk)
                b = min(last, obs.lk - 1)
                a = int(round(2 * centre - b))
                w = last - a + 1
                if a > 0 and w >= 1:
                    cands.add(w)
    return sorted(cands)


def _fit_mask(observations):
    fits, misses = [], []
    for causal in ("none", "top_left", "bottom_right"):
        windows = [None] if causal == "none" else [None] + _window_candidates(observations)
        for w in windows:
            modes, miss = _first_mismatch(causal, w, observations)
            if modes is not None:
                fits.append((causal, w, modes))
            elif w is None:
                misses.append((causal, miss))
    return fits, misses


def _window_lower_bound(causal, observations):
    bound = 1
    for obs in observations:
        for i in range(obs.lq):
            last = _last_key(causal, i, obs.lq, obs.lk)
            if last >= 0:
                bound = max(bound, last + 1)
    return bound


def _mask_probe(oracle, name, why, lq, lk, mapping_box):
    q, k, v, codes = _mask_probe_inputs(oracle, lq, lk)
    out = oracle(name, why, q, k, v)
    rows = []
    for i in range(lq):
        summaries = [_summarise_row(out[h, i, :]) for h in range(oracle.heads_q)]
        bad = next((r for r in summaries if r[0] == "bad"), None)
        if bad is not None:
            raise Abstain(f"outside the softmax family: {bad[1]}",
                          {"probe": name, "lq": lq, "lk": lk, "row": i, "output_row": out[0, i, :4].tolist()})
        kinds = {r[0] for r in summaries}
        if len(kinds) != 1 or (kinds == {"vals"} and np.max(np.ptp(np.array([r[1:] for r in summaries]), axis=0))
                               > float(np.max(_range_tolerance(lk)))):
            raise Abstain("query heads disagree on the visible keys of one row", {"probe": name, "row": i})
        rows.append(summaries[0])
    rows_ok = np.array([r[0] == "vals" for r in rows])
    if rows_ok.any():
        mapping = _decode_heads(out, codes, rows_ok)
        if mapping_box and mapping_box[0] != mapping:
            raise Abstain("head mapping changes between calls", {"probe": name, "maps": [mapping_box[0], mapping]})
        mapping_box[:] = [mapping]
    return MaskObservation(lq, lk, rows), (q, k, v, out)


def _scale_probe_inputs(oracle, n, rows_keys, y_for):
    d = oracle.head_dim
    q = np.zeros((oracle.heads_q, n, d))
    k = np.zeros((oracle.heads_kv, n, d))
    v = np.zeros((oracle.heads_kv, n, d))
    for j in range(n):
        k[:, j, j] = 1.0
        v[:, j, j] = 1.0
    points = []
    slot = 0
    for i, keys in enumerate(rows_keys):
        for j in keys:
            if j == i:
                continue
            y = y_for(slot, i)
            slot += 1
            q[:, i, j] = y
            points.append((i, j, y))
    return q, k, v, points


def _read_logits(out, points):
    data = []
    for i, j, y in points:
        wi = out[:, i, i]
        wj = out[:, i, j]
        if np.any(wi <= 0) or np.any(wj <= 0) or not np.all(np.isfinite(wi)) or not np.all(np.isfinite(wj)):
            continue
        t = np.log(wj) - np.log(wi)
        if np.max(t) - np.min(t) > 1e-4 * (1 + abs(float(t[0]))):
            raise Abstain("query heads apply different logit transforms", {"row": i, "key": j, "t": t.tolist()})
        data.append((y, float(t[0])))
    return data


def _fit_error(ys, ts, s, c):
    u = s * ys
    pred = u if c is None else c * np.tanh(u / c)
    return np.max(np.abs(pred - ts) / (1e-5 * (1.0 + np.abs(ts))))


def _best_scale(ys, ts, c):
    if c is None:
        return float(np.sum(ys * ts) / np.sum(ys * ys))
    ratio = np.clip(ts / c, -1 + 1e-12, 1 - 1e-12)
    slopes = c * np.arctanh(ratio) / ys
    unsaturated = np.abs(ratio) < 0.95
    return float(np.median(slopes[unsaturated] if unsaturated.sum() >= 2 else slopes))


def _fit_scale_softcap(data):
    ys = np.array([p[0] for p in data])
    ts = np.array([p[1] for p in data])
    s_lin = _best_scale(ys, ts, None)
    err_lin = _fit_error(ys, ts, s_lin, None)
    tmax = float(np.max(np.abs(ts)))
    grid = np.exp(np.linspace(math.log(tmax * (1 + 1e-6)), math.log(1e7), 4000))
    errs = np.array([_fit_error(ys, ts, _best_scale(ys, ts, c), c) for c in grid])
    best = int(np.argmin(errs))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    for _ in range(80):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        e1 = _fit_error(ys, ts, _best_scale(ys, ts, m1), m1)
        e2 = _fit_error(ys, ts, _best_scale(ys, ts, m2), m2)
        if e1 < e2:
            hi = m2
        else:
            lo = m1
    c_best = (lo + hi) / 2
    s_cap = _best_scale(ys, ts, c_best)
    err_cap = _fit_error(ys, ts, s_cap, c_best)
    ok = errs <= 1.0
    c_min_consistent = float(grid[np.argmax(ok)]) if ok.any() else None
    return {"s_lin": s_lin, "err_lin": float(err_lin), "c": float(c_best), "s_cap": s_cap,
            "err_cap": float(err_cap), "c_min_consistent": c_min_consistent, "tmax": tmax, "n": len(ys)}


def _visible_keys(causal, window, n):
    rows = []
    for i in range(n):
        r = _predicted_range(causal, window, i, n, n)
        rows.append([] if r is None else list(range(r[0], r[1] + 1)))
    return rows


def _identify_scale(oracle, causal, window):
    n = min(oracle.head_dim, 16)
    rows_keys = _visible_keys(causal, window, n)
    if sum(max(len(keys) - 1, 0) for keys in rows_keys) == 0:
        return None
    q, k, v, pts = _scale_probe_inputs(oracle, n, rows_keys,
                                       lambda slot, i: SMALL_Y[slot % len(SMALL_Y)] * (1 if slot % 2 == 0 else -1))
    out = oracle("scale_small", "one-hot keys and values read each softmax weight; small q.k sets the slope", q, k, v)
    data = _read_logits(out, pts)
    if not data:
        raise Abstain("no readable logit ratios", {"probe": "scale_small"})
    s0 = float(np.median([t / y for y, t in data]))
    if not s0 > 0:
        raise Abstain("logit slope is not positive", {"probe": "scale_small", "slope": s0})

    jitter = oracle.rng.uniform(1.003, 1.047, size=len(LOGIT_TARGETS)) * (1 + np.sqrt(2) * 1e-3)

    def y_large(slot, i):
        sign = 1 if i % 2 == 0 else -1
        idx = (slot * 5 + i) % len(LOGIT_TARGETS)
        return sign * LOGIT_TARGETS[idx] * jitter[idx] / s0

    q, k, v, pts = _scale_probe_inputs(oracle, n, rows_keys, y_large)
    out = oracle("softcap_sweep", "logits up to +-84, jittered off the bf16/fp16 grid, one sign per row: tanh bend "
                 "shows a cap and rounding of large logits shows reduced precision", q, k, v)
    data += _read_logits(out, pts)
    q, k, v, pts = _scale_probe_inputs(oracle, n, rows_keys, lambda slot, i: -y_large(slot, i))
    out = oracle("softcap_sweep_flip", "same sweep with signs flipped: tests odd symmetry", q, k, v)
    data += _read_logits(out, pts)
    return _fit_scale_softcap(data)


def _long_probe(oracle, bottom_right, mapping_box, long_sizes=None, noncausal=False):
    default = ([LONG_BOTTOM_RIGHT_LK, 1024, 128], [LONG_TOP_LEFT_LQ, 1024, 128])
    sizes = list((long_sizes or default)[0 if (bottom_right or noncausal) else 1])
    why = ("non-causal fit: two rows against many keys must stay uniform (distance biases, length rules)"
           if noncausal else "long probe reveals a long window: two rows x many keys (bottom-right) or many rows x "
           "two keys (top-left, row i sees key j only if the window reaches i - j)")
    for size in sizes:
        lq, lk = (2, size) if (bottom_right or noncausal) else (size, 2)
        try:
            obs, _ = _mask_probe(oracle, f"mask_long_{lq}x{lk}", why + "; shorter sizes are tried only if the "
                                 "target rejects this one", lq, lk, mapping_box)
            return obs
        except Abstain as exc:
            if "target raised" not in exc.reason:
                raise
    return None


def _mask_stage(oracle, mapping_box, extra, long_sizes=None):
    observations = []
    obs, first = _mask_probe(oracle, "mask_wide", "q=0 makes weights uniform on visible keys; Lq<Lk separates "
                             "top-left from bottom-right", 7, 13, mapping_box)
    observations.append(obs)
    out_again = oracle("repeat_mask_wide", "same input again: dropout or nondeterminism", *first[:3])
    if not np.array_equal(first[3], out_again, equal_nan=True):
        diff = np.nanmax(np.abs(first[3] - out_again))
        raise Abstain("nondeterministic output for an identical input", {"probe": "repeat_mask_wide",
                                                                          "max_abs_diff": float(diff)})
    obs, _ = _mask_probe(oracle, "mask_tall", "Lq>Lk: bottom-right leaves early rows with no key (empty-row rule)",
                         13, 7, mapping_box)
    observations.append(obs)
    obs, _ = _mask_probe(oracle, "mask_decode", "Lq=1 decode call: kernels that switch masks for a single query "
                         "show it here", 1, 13, mapping_box)
    observations.append(obs)
    fits, misses = _fit_mask(observations)
    causal_kinds = {f[0] for f in fits}
    if len(causal_kinds) == 1 and (causal_kinds == {"none"} or any(f[1] is None for f in fits)):
        obs = _long_probe(oracle, causal_kinds == {"bottom_right"}, mapping_box, long_sizes,
                          noncausal=causal_kinds == {"none"})
        if obs is not None:
            observations.append(obs)
            fits, misses = _fit_mask(observations)
    if len(fits) == 1 and fits[0][1] is not None and not fits[0][2]:
        causal, w = fits[0][0], fits[0][1]
        lq = (w + 1) if causal == "top_left" else 2
        obs, _ = _mask_probe(oracle, "mask_empty_row", "window known; Lk=1 with this Lq forces a row with no key",
                             lq, 1, mapping_box)
        observations.append(obs)
        fits, misses = _fit_mask(observations)
    if not fits:
        detail = []
        for causal, (obs, row, why) in misses:
            detail.append({"hypothesis": causal, "lq": obs.lq, "lk": obs.lk, "row": row, "why": why,
                           "observed": list(obs.rows[row]) if row >= 0 else None})
        raise Abstain("no causal/window hypothesis explains the visible key ranges", {"mismatches": detail})
    extra["observations"] = observations
    return fits


def _choose_fit(fits, observations, max_len=None):
    causal_set = sorted({f[0] for f in fits})
    modes = set()
    for f in fits:
        modes |= f[2] if f[2] else {"nan", "zero", "uniform"}
    unbounded = [f for f in fits if f[1] is None]
    chosen = unbounded[0] if unbounded else min(fits, key=lambda f: f[1])
    if chosen[0] == "none":
        windows = [None]
    elif unbounded:
        bound = _window_lower_bound(chosen[0], observations)
        windows = [None] if max_len is not None and bound >= max_len else [None, f">={bound}"]
    else:
        windows = sorted({f[1] for f in fits})
    classes = {"causal": causal_set, "window": windows, "empty_rows": sorted(modes)}
    empty_rows = next(iter(modes)) if len(modes) == 1 else "nan"
    return chosen[0], chosen[1], empty_rows, classes


def _f(x, scale, softcap):
    u = scale * x
    return u if softcap is None else softcap * np.tanh(u / softcap)


def _top_logit_probe(oracle, causal, window, scale, softcap):
    n = min(oracle.head_dim, 16)
    rows_keys = _visible_keys(causal, window, n)
    rows = [(i, [j for j in keys if j != i]) for i, keys in enumerate(rows_keys)]
    rows = [(i, others) for i, others in rows if len(others) >= 2]
    if not rows:
        return 0.0
    d = oracle.head_dim
    q = np.zeros((oracle.heads_q, n, d))
    k = np.zeros((oracle.heads_kv, n, d))
    v = np.zeros((oracle.heads_kv, n, d))
    for j in range(n):
        k[:, j, j] = 1.0
        v[:, j, j] = 1.0
    plan = []
    for idx, (i, others) in enumerate(rows):
        top = TOP_LOGIT * (0.5 + 0.5 * (idx + 1) / len(rows)) * (1 + 1e-3 * math.sqrt(idx + 2))
        gap = TOP_GAPS[idx % len(TOP_GAPS)]
        a, b = others[0], others[1]
        ya, yb = np.float32(top / scale), np.float32((top - gap) / scale)
        q[:, i, a], q[:, i, b] = ya, yb
        plan.append((i, a, b, float(ya), float(yb)))
    out = oracle("logit_top", "deterministic: two keys per row at logits up to 240 with a non-dyadic gap; the "
                 "weight ratio separates exact softmax from clamped or bf16/fp16-rounded logits", q, k, v)
    for i, a, b, ya, yb in plan:
        wa, wb = out[:, i, a], out[:, i, b]
        if np.any(wa <= 0) or np.any(wb <= 0) or not np.all(np.isfinite(wa)) or not np.all(np.isfinite(wb)):
            raise Abstain("large-logit probe: a weight underflowed or is not finite", {"row": i})
        seen = np.log(wa) - np.log(wb)
        want = _f(ya, scale, softcap) - _f(yb, scale, softcap)
        top = abs(_f(ya, scale, softcap))
        tol = TOP_TOL_ABS + 4e-6 * abs(scale * ya)
        if np.max(np.abs(seen - want)) > tol:
            raise Abstain("logit difference at large magnitude disagrees with exact softmax (clamp, saturation or "
                          "reduced precision)", {"probe": "logit_top", "row": i, "logit": float(scale * ya),
                                                 "want": float(want), "seen": float(seen[0])})
    return float(max(scale * p[3] for p in plan))


def _envelope(oracle, fit_tmax, top_checked):
    mask = [p for p in oracle.log if p["probe"].startswith(("mask", "repeat"))]
    measuring = [p for p in oracle.log if p["probe"] in SCALE_PROBES or p["probe"].startswith("verify_")]
    return {
        "mask_window": {"max_lq": max((p["lq"] for p in mask), default=0),
                        "max_lk": max((p["lk"] for p in mask), default=0)},
        "scale": {"max_lq": max((p["lq"] for p in measuring), default=0),
                  "max_lk": max((p["lk"] for p in measuring), default=0)},
        "precision_clamp": {"max_abs_logit": round(max(top_checked, fit_tmax), 3),
                            "basis": "deterministic probes only (softcap sweep, logit_top)"},
        "verify_sampled_max_abs_logit": round(oracle.max_logit, 3),
        "queries": len(oracle.log),
    }


def _too_big(oracle, lq, lk, cap):
    over_elements = cap is not None and oracle.elements_for(lq, lk) > cap
    over_work = oracle.max_work is not None and oracle.heads_q * lq * lk * 2 * oracle.head_dim > oracle.max_work
    return over_elements or over_work


def _shrink(oracle, lq, lk, cap, keep_lq_one):
    while _too_big(oracle, lq, lk, cap) and (lq > 1 or lk > 1):
        lq = 1 if keep_lq_one else max(1, lq * 3 // 4)
        lk = max(1, lk * 3 // 4)
    return lq, lk


def _verify_shapes(oracle, rng, calls, max_len):
    top = max_len or DEFAULT_MAX_LEN
    left = oracle.elements_left()
    cap = None if left is None else left // max(calls, 1)

    def draw(lo, hi):
        return int(rng.integers(lo, max(lo, hi) + 1))

    short = draw(1, max(1, top // 8))
    plans = [(1, draw(2, top)), (min(top, short + draw(8, top)), short), (top, top)]
    while len(plans) < calls:
        plans.append((draw(1, top), draw(1, top)))
    shapes = []
    for idx, (lq, lk) in enumerate(plans[:calls]):
        shapes.append(_shrink(oracle, lq, lk, cap, keep_lq_one=idx == 0))
    return shapes


def _verify(oracle, spec, max_len, evidence):
    calls = min(VERIFY_CALLS, oracle.budget - len(oracle.log))
    if calls < 1:
        raise BudgetExceeded("no query left for random verification")
    seed = int(oracle.seed)
    rng = np.random.default_rng([seed, 7])
    shapes = _verify_shapes(oracle, rng, calls, max_len)
    gains = [VERIFY_GAINS[(idx + 2) % len(VERIFY_GAINS)] for idx in range(len(shapes))]
    evidence["verify"] = {"seed": seed, "shapes": [list(sh) for sh in shapes], "gains": gains}
    module = load_numpy_module(spec)
    d = oracle.head_dim
    for (lq, lk), gain in zip(shapes, gains):
        q = rng.standard_normal((oracle.heads_q, lq, d)) * gain
        k = rng.standard_normal((oracle.heads_kv, lk, d)) * gain
        v = rng.standard_normal((oracle.heads_kv, lk, d))
        q, k, v = (x.astype(np.float32).astype(np.float64) for x in (q, k, v))
        out = oracle(f"verify_{lq}x{lk}", "random shape and inputs drawn from a per-run seed; prediction must match",
                     q, k, v)
        pred = module.run(q, k, v, dtype=np.float64)
        nan_pred, nan_out = np.isnan(pred), np.isnan(out)
        if not np.array_equal(nan_pred, nan_out):
            h, i, c = np.argwhere(nan_pred != nan_out)[0]
            raise Abstain("NaN pattern differs from the identified spec",
                          {"probe": f"verify_{lq}x{lk}", "head": int(h), "row": int(i), "seed": seed})
        err = np.abs(np.where(nan_pred, 0, pred - out)) / (1.0 + np.abs(np.where(nan_pred, 0, pred)))
        index = np.asarray(spec.head_map, dtype=np.intp)
        logit_size = np.abs(np.matmul(q, np.swapaxes(k[index], 1, 2)) * spec.scale).max(axis=2, initial=0.0)
        err = err / (1.0 + LOGIT_ROUNDING * logit_size[:, :, None] / VERIFY_TOL)
        oracle.max_logit = max(oracle.max_logit, float(logit_size.max(initial=0.0)))
        if np.max(err) > VERIFY_TOL:
            h, i, c = np.unravel_index(int(np.argmax(err)), err.shape)
            raise Abstain("target differs from the best in-family explanation",
                          {"probe": f"verify_{lq}x{lk}", "head": int(h), "row": int(i), "col": int(c),
                           "predicted": float(pred[h, i, c]), "observed": float(out[h, i, c]),
                           "rel_err": float(err[h, i, c]), "seed": seed, "candidate": spec.to_dict()})


def identify(attn, heads_q: int, heads_kv: int, head_dim: int, budget: int = 24, long_sizes=None,
             max_len: int | None = None, max_elements: int | None = None, seed: int | None = None,
             max_work: int | None = None) -> Result:
    oracle = Oracle(attn, heads_q, heads_kv, head_dim, budget, max_elements)
    oracle.max_work = max_work
    oracle.max_logit = 0.0
    oracle.seed = secrets.randbits(63) if seed is None else int(seed)
    oracle.rng = np.random.default_rng([oracle.seed, 3])
    if head_dim < MOMENT_COLUMNS + 1:
        return Result("abstain", None, {}, 0, [], "head_dim < 5: mask probe needs 4 moment columns and a head code",
                      {"head_dim": head_dim})
    if heads_q % heads_kv:
        return Result("abstain", None, {}, 0, [], "heads_q is not a multiple of heads_kv", {})
    try:
        mapping_box = []
        extra = {}
        fits = _mask_stage(oracle, mapping_box, extra, long_sizes)
        causal, window, empty_rows, classes = _choose_fit(fits, extra["observations"], max_len)
        if not mapping_box:
            raise Abstain("no row had a visible key, head map unreadable", {})
        head_map = mapping_box[0]
        label = head_map_label(head_map, heads_kv)
        classes["head_map"] = [label]
        classes["head_map_table"] = list(head_map)
        fit = _identify_scale(oracle, causal, window)
        if fit is None:
            scale, softcap = default_scale(head_dim), None
            classes["scale"] = ["unobservable"]
            classes["softcap"] = ["unobservable"]
        else:
            classes["fit"] = fit
            if fit["err_lin"] <= 1.0:
                scale, softcap = fit["s_lin"], None
                bound = fit["c_min_consistent"]
                classes["softcap"] = [None] if bound is None else [None, f">={bound:.4g}"]
            elif fit["err_cap"] <= 1.0:
                scale, softcap = fit["s_cap"], fit["c"]
                classes["softcap"] = [softcap]
            else:
                raise Abstain("logits are neither linear nor tanh-capped in q.k",
                              {"err_linear": fit["err_lin"], "err_softcap": fit["err_cap"], "points": fit["n"]})
            classes["scale"] = [scale]
            classes["scale_is_default"] = abs(scale - default_scale(head_dim)) <= 1e-4 * default_scale(head_dim)
        top_checked = 0.0 if fit is None else _top_logit_probe(oracle, causal, window, scale, softcap)
        spec = AttnSpec(heads_q, heads_kv, head_dim, scale, softcap, causal, window, empty_rows, head_map)
        _verify(oracle, spec, max_len, classes)
        fit_tmax = fit["tmax"] if fit is not None else 0.0
        classes["envelope"] = _envelope(oracle, fit_tmax, top_checked)
        bounded = [key for key in ("softcap",) if len(classes.get(key, [])) == 2
                   and isinstance(classes[key][1], str) and classes[key][1].startswith(">=")]
        unresolved = [key for key in ("causal", "window", "empty_rows", "head_map", "scale", "softcap")
                      if key in classes and len(classes[key]) != 1 and key not in bounded]
        unresolved += [key for key in ("scale", "softcap") if classes.get(key) == ["unobservable"]]
        classes["bounded"] = bounded
        status = "equivalence" if unresolved else "identified"
        classes["unresolved"] = sorted(set(unresolved))
        return Result(status, spec, classes, len(oracle.log), oracle.log)
    except Abstain as exc:
        return Result("abstain", None, {}, len(oracle.log), oracle.log, exc.reason, exc.counterexample)
    except BudgetExceeded as exc:
        return Result("abstain", None, {}, len(oracle.log), oracle.log, str(exc), {})

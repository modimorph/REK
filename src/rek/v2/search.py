"""Bounded composition search for REK v2: staged enumeration over the public grammar with observational-equivalence pruning, epilogue and constant fitting, active probe selection, confirmation and abstention."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from rek.v2 import ir as IR

ATOL, RTOL = 2e-6, 2e-5
LOOSE_ATOL, LOOSE_RTOL = 2e-3, 8e-2
EPS = ("eps",)
EPS_LOG_LO, EPS_LOG_HI = -14.0, -0.3
EPS_WITNESS = 1e-3
EPS_SCREEN = 1e-9
INV_SQRT2 = 0.7071067811865476
SQRT_2_OVER_PI = 0.7978845608028654


@dataclass
class Caps:
    levels: int = 3
    max_candidates: int = 400000
    max_nodes: int = IR.MAX_NODES
    max_depth: int = IR.SOLVER_MAX_DEPTH
    enum_seconds: float = 22.0
    shortlist: int = 400


@dataclass
class Obs:
    inputs: dict
    outputs: dict | None
    tag: str


@dataclass
class Candidate:
    tree: tuple
    epi: tuple
    eps: float | None = None
    alpha: float | None = None
    beta: float | None = None
    gamma: float | None = None
    params: list | None = None
    unsnapped: dict | None = None
    score: float = math.inf
    ops: int = 0

    def has_eps(self) -> bool:
        return contains_eps(self.tree)


def X(name):
    return ("in", name)


def C(v):
    return ("c", float(v))


def contains_eps(t) -> bool:
    if t[0] == "eps":
        return True
    if t[0] in ("in", "c", "p"):
        return False
    return any(contains_eps(a) for a in t[1:])


def tree_ops(t, seen=None) -> int:
    seen = set() if seen is None else seen
    if t[0] in ("in", "c", "eps", "p") or t in seen:
        return 0
    seen.add(t)
    return 1 + sum(tree_ops(a, seen) for a in t[1:])


def tree_depth(t) -> int:
    if t[0] in ("in", "c", "eps", "p"):
        return 0
    return 1 + max(tree_depth(a) for a in t[1:])


def ev(t, inp: dict, eps: float, memo: dict):
    if t in memo:
        return memo[t]
    op = t[0]
    if op == "in":
        v = inp[t[1]]
    elif op == "c":
        v = np.float64(t[1])
    elif op == "p":
        v = np.float64(inp["__params"][t[1]])
    elif op == "eps":
        v = np.float64(eps)
    elif op in IR.UNARY:
        v = IR.eval_unary(op, ev(t[1], inp, eps, memo))
    elif op in IR.REDUCE:
        a = ev(t[1], inp, eps, memo)
        a = np.broadcast_to(a, inp["x"].shape)
        v = IR.eval_reduce(op, a, "mat")
    else:
        v = IR.eval_binary(op, ev(t[1], inp, eps, memo), ev(t[2], inp, eps, memo))
    memo[t] = v
    return v


def roots_for(inputs: tuple[str, ...]) -> list[tuple]:
    out = [X("x")]
    if "r" in inputs:
        out += [("add", X("x"), X("r")), X("r"), ("sub", X("x"), X("r")), ("sub", X("r"), X("x"))]
    return out


def _gelu_erf(t):
    return ("mul", ("mul", t, C(0.5)), ("add", ("erf", ("mul", t, C(INV_SQRT2))), C(1.0)))


def _gelu_tanh(t):
    cube = ("mul", ("square", t), t)
    inner = ("mul", ("add", t, ("mul", cube, C(0.044715))), C(SQRT_2_OVER_PI))
    return ("mul", ("mul", t, C(0.5)), ("add", ("tanh", inner), C(1.0)))


def stages_for(inputs: tuple[str, ...]) -> list[tuple[str, object]]:
    st: list[tuple[str, object]] = []
    for u in IR.UNARY:
        st.append((u, lambda t, u=u: (u, t)))
    for u in ("sigmoid", "tanh", "erf", "abs", "exp"):
        st.append(("gate_" + u, lambda t, u=u: ("mul", t, (u, t))))
    st += [("gelu_erf", _gelu_erf), ("gelu_tanh", _gelu_tanh), ("quick_gelu", lambda t: ("mul", t, ("sigmoid", ("mul", t, C(1.702)))))]
    st += [("center_mean", lambda t: ("sub", t, ("mean", t))), ("center_max", lambda t: ("sub", t, ("max", t)))]
    for red in ("mean", "sum"):
        st.append(("rms_in_" + red, lambda t, red=red: ("mul", t, ("rsqrt", ("add", (red, ("square", t)), EPS)))))
        st.append(("rms_noeps_" + red, lambda t, red=red: ("mul", t, ("rsqrt", (red, ("square", t))))))
        st.append(("rms_out_" + red, lambda t, red=red: ("div", t, ("add", ("sqrt", (red, ("square", t))), EPS))))
    st.append(("div_sum", lambda t: ("div", t, ("sum", t))))
    for red in ("mean", "sum"):
        st.append(("div_" + red + "abs", lambda t, red=red: ("div", t, (red, ("abs", t)))))
    have = {("sub", "mean", None), ("sub", "max", None), ("div", "sum", None), ("div", "mean", "abs"), ("div", "sum", "abs"), ("div", "max", None), ("div", "max", "abs")}
    for op in ("sub", "div"):
        for red in ("mean", "sum", "max"):
            for gname in (None, "abs", "square"):
                if (op, red, gname) in have:
                    continue
                st.append((f"{op}_{red}_{gname}", lambda t, op=op, red=red, gname=gname: (op, t, (red, t if gname is None else (gname, t)))))
    st += [
        ("div_max", lambda t: ("div", t, ("max", t))),
        ("div_maxabs", lambda t: ("div", t, ("max", ("abs", t)))),
        ("div_maxabs_eps", lambda t: ("div", t, ("add", ("max", ("abs", t)), EPS))),
        ("half", lambda t: ("mul", t, C(0.5))),
        ("double", lambda t: ("mul", t, C(2.0))),
        ("plus_one", lambda t: ("add", t, C(1.0))),
        ("minus_one", lambda t: ("sub", t, C(1.0))),
    ]
    if "w" in inputs:
        st += [("mul_w", lambda t: ("mul", t, X("w"))), ("mul_1pw", lambda t: ("mul", t, ("add", X("w"), C(1.0))))]
    if "b" in inputs:
        st.append(("add_b", lambda t: ("add", t, X("b"))))
    st += [("add_x", lambda t: ("add", t, X("x"))), ("mul_x", lambda t: ("mul", t, X("x")))]
    if "r" in inputs:
        st.append(("add_r", lambda t: ("add", t, X("r"))))
    return st


INVERTIBLE = ("tanh", "sigmoid", "erf", "exp")
U_FORM_MAX_OPS = 6
LEGACY_EPI = {
    ("id",): ("plain", None, "1", "0"),
    ("alpha",): ("alpha", None, "1", "0"),
    ("beta",): ("beta", None, "1", "0"),
    ("w",): ("plain", None, "w", "0"),
    ("1pw",): ("plain", None, "1pw", "0"),
    ("w", "b"): ("plain", None, "w", "b"),
    ("1pw", "b"): ("plain", None, "1pw", "b"),
    ("b",): ("plain", None, "1", "b"),
}


def norm_epi(epi: tuple) -> tuple:
    return LEGACY_EPI.get(tuple(epi), tuple(epi))


def _wb_options(inputs: tuple[str, ...]) -> list[tuple[str, str]]:
    ws = ["1"] + (["w", "1pw"] if "w" in inputs else [])
    bs = ["0"] + (["b"] if "b" in inputs else [])
    return [(w, b) for w in ws for b in bs]


def epilogues_for(inputs: tuple[str, ...]) -> list[tuple]:
    out = [("plain", None, w, b) for w, b in _wb_options(inputs)]
    out += [("alpha", None, "1", "0"), ("beta", None, "1", "0"), ("ab", None, "1", "0")]
    out += [("u2", None, w, b) for w, b in _wb_options(inputs) if w != "1pw" and (w, b) != ("1", "0")]
    for u in INVERTIBLE:
        out += [("u", u, w, b) for w, b in _wb_options(inputs) if w != "1pw"]
        out += [("u2", u, w, b) for w, b in _wb_options(inputs) if w != "1pw"]
        out.append(("xu", u, "1", "0"))
    return out


def _row_ls(V: np.ndarray, z: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = float(np.count_nonzero(m))
    Vm = np.where(m[None, :], V, 0.0)
    zm = np.where(m, z, 0.0)
    mv = Vm.sum(axis=1) / k
    mz = zm.sum() / k
    dv = np.where(m[None, :], V - mv[:, None], 0.0)
    var = np.einsum("ij,ij->i", dv, dv) / k
    cov = (dv @ np.where(m, z - mz, 0.0)) / k
    a = np.where(var > 0, cov / np.where(var > 0, var, 1.0), 0.0)
    return a, mz - a * mv


def basis_for(inputs: tuple[str, ...]) -> dict[str, tuple]:
    out = {"x": X("x"), "sqx": ("square", X("x")), "absx": ("abs", X("x"))}
    if "r" in inputs:
        out["r"] = X("r")
        out["h"] = ("add", X("x"), X("r"))
    if "w" in inputs:
        out["wx"] = ("mul", X("x"), X("w"))
        out["w"] = X("w")
    if "b" in inputs:
        out["b"] = X("b")
    return out


def epi_ops(epi: tuple) -> int:
    kind, _, w, b = norm_epi(epi)
    if kind == "lin2":
        return 4
    n = {"plain": 0, "alpha": 1, "beta": 1, "ab": 2, "u": 2, "u2": 3, "xu": 3}[kind]
    return n + {"1": 0, "w": 1, "1pw": 2}[w] + (1 if b == "b" else 0)


def inverse_unary(u: str | None, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(all="ignore"):
        if u is None:
            z = np.asarray(t, dtype=np.float64)
            m = np.isfinite(z)
        elif u == "tanh":
            m = np.abs(t) < 0.999
            z = np.arctanh(np.where(m, t, 0.0))
        elif u == "sigmoid":
            m = (t > 1e-3) & (t < 1.0 - 1e-3)
            tt = np.where(m, t, 0.5)
            z = np.log(tt / (1.0 - tt))
        elif u == "exp":
            m = (t > 1e-30) & (t < 1e30)
            z = np.log(np.where(m, t, 1.0))
        else:
            m = np.abs(t) < 0.999
            tt = np.where(m, t, 0.0)
            z = np.sign(tt) * np.sqrt(-np.log(1.0 - tt * tt) * 0.8)
            for _ in range(6):
                z = z - (IR._erf(z) - tt) / (1.1283791670955126 * np.exp(-z * z))
    return z, m & np.isfinite(z)


def _wb_arrays(w: str, b: str, wv, bv):
    W = 1.0 if w == "1" else (wv if w == "w" else wv + 1.0)
    B = 0.0 if b == "0" else bv
    return W, B


def apply_epi(epi: tuple, core, inp: dict, alpha=None, beta=None):
    kind, u, w, b = norm_epi(epi)
    wv = inp.get("w")
    bv = inp.get("b")
    with np.errstate(all="ignore"):
        if kind == "alpha":
            return core * alpha
        if kind == "beta":
            return core + beta
        if kind == "ab":
            return core * alpha + beta
        if kind == "plain":
            inner = core
        elif kind == "u":
            inner = IR.eval_unary(u, core * alpha)
        elif kind == "u2":
            inner = core * alpha + beta if u is None else IR.eval_unary(u, core * alpha + beta)
        else:
            inner = inp["x"] * IR.eval_unary(u, core * alpha)
        W, B = _wb_arrays(w, b, wv, bv)
        return inner * W + B


def fit_ab_inverse(epi: tuple, cores: list, ys: list, inps: list) -> tuple[float, float]:
    kind, u, w, b = norm_epi(epi)
    zs, vs = [], []
    for core, y, inp in zip(cores, ys, inps):
        cv = np.broadcast_to(core, y.shape)
        if kind == "ab":
            m = np.isfinite(y) & np.isfinite(cv)
            zs.append(y[m])
            vs.append(cv[m])
            continue
        W, B = _wb_arrays(w, b, inp.get("w"), inp.get("b"))
        with np.errstate(all="ignore"):
            t = (y - B) / W
        z, m = inverse_unary(u, np.broadcast_to(t, y.shape))
        m = m & np.isfinite(cv) & (np.abs(np.broadcast_to(W, y.shape)) > 1e-3)
        zs.append(z[m])
        vs.append(cv[m])
    z = np.concatenate(zs) if zs else np.zeros(0)
    v = np.concatenate(vs) if vs else np.zeros(0)
    if z.size < 4:
        return 0.0, 0.0
    vm, zm = float(np.mean(v)), float(np.mean(z))
    var = float(np.mean((v - vm) ** 2))
    if var <= 0 or not math.isfinite(var):
        return 0.0, 0.0
    a = float(np.mean((v - vm) * (z - zm))) / var
    return a, zm - a * vm


def fit_alpha_inverse(epi: tuple, cores: list, ys: list, inps: list) -> float:
    kind, u, w, b = norm_epi(epi)
    num = den = 0.0
    for core, y, inp in zip(cores, ys, inps):
        W, B = _wb_arrays(w, b, inp.get("w"), inp.get("b"))
        with np.errstate(all="ignore"):
            t = (y - B) / W
            if kind == "xu":
                t = t / inp["x"]
        z, m = inverse_unary(u, np.broadcast_to(t, y.shape))
        cv = np.broadcast_to(core, y.shape)
        m = m & np.isfinite(cv) & (np.abs(np.broadcast_to(W, y.shape)) > 1e-3)
        if kind == "xu":
            m = m & (np.abs(inp["x"]) > 1e-3)
        num += float(np.sum(np.where(m, cv * z, 0.0)))
        den += float(np.sum(np.where(m, cv * cv, 0.0)))
    return num / den if den > 0 and math.isfinite(num) else 0.0


def _flat(vals: list) -> np.ndarray:
    return np.concatenate([np.ravel(v) for v in vals])


def _sig_key(flat: np.ndarray, has_eps: bool) -> bytes:
    f = flat.astype(np.float32)
    bits = (f.view(np.int32) >> 8).tobytes()
    return (b"e" if has_eps else b"n") + bits


class Enumerator:
    def __init__(self, inputs: tuple[str, ...], probes: list[dict], y: np.ndarray, caps: Caps, stress: dict | None = None):
        self.inputs = inputs
        self.probes = probes
        self.stress = stress
        self.y = y
        self.caps = caps
        self.shape_flat = [p["x"].shape for p in probes]
        self.wf = self._vec_flat("w", 1.0)
        self.bf = self._vec_flat("b", 0.0)
        self.xf = _flat([p["x"] for p in probes])
        self.big = _flat([np.broadcast_to(np.mean(np.square(p["x"]), axis=-1, keepdims=True) >= 2.0, p["x"].shape) for p in probes])
        self.basis = []
        for name, bt in basis_for(inputs).items():
            with np.errstate(all="ignore"):
                bf = _flat([np.broadcast_to(ev(bt, p, 0.0, {}), p["x"].shape) for p in probes])
            self.basis.append((name, bf))
        self.allowed_loose = LOOSE_ATOL + LOOSE_RTOL * np.abs(y)
        self.count = 0
        self.truncated = False

    def _vec_flat(self, name, default):
        if name not in self.inputs:
            return np.full(sum(int(np.prod(s)) for s in self.shape_flat), default)
        return _flat([np.broadcast_to(p[name], p["x"].shape) for p in self.probes])

    def value(self, t, memos: list[dict], eps: float = EPS_WITNESS) -> np.ndarray | None:
        vals = []
        with np.errstate(all="ignore"):
            for p, m in zip(self.probes, memos):
                v = ev(t, p, eps, m)
                vals.append(np.broadcast_to(v, p["x"].shape))
        flat = _flat(vals)
        if not np.all(np.isfinite(flat)) or np.max(np.abs(flat)) > 1e30:
            return None
        return flat

    def stress_mask(self, t, memo: dict) -> bytes:
        if self.stress is None:
            return b""
        with np.errstate(all="ignore"):
            v = np.broadcast_to(ev(t, self.stress, EPS_WITNESS, memo), self.stress["x"].shape)
        return np.packbits(np.isfinite(v)).tobytes()

    def screen(self, trees: list[tuple], V: np.ndarray) -> list[Candidate]:
        y, allow = self.y, self.allowed_loose
        hits: list[Candidate] = []
        has_eps = np.array([contains_eps(t) for t in trees])
        small = np.array([tree_ops(t) <= U_FORM_MAX_OPS for t in trees]) & ~has_eps
        inp = {"w": self.wf, "b": self.bf, "x": self.xf}
        for epi in epilogues_for(self.inputs):
            kind, u, w, b = epi
            rows = np.arange(len(trees))
            if kind in ("alpha", "beta", "ab"):
                rows = np.nonzero(~has_eps)[0]
            elif kind in ("u", "xu", "u2"):
                rows = np.nonzero(small)[0]
            if rows.size == 0:
                continue
            Vs = V[rows]
            with np.errstate(all="ignore"):
                if kind == "alpha":
                    den = np.einsum("ij,ij->i", Vs, Vs)
                    a = np.where(den > 0, (Vs @ y) / np.where(den > 0, den, 1.0), 0.0)
                    P = Vs * a[:, None]
                elif kind == "beta":
                    P = Vs + np.mean(y[None, :] - Vs, axis=1)[:, None]
                elif kind == "ab":
                    a, bb = _row_ls(Vs, y, np.ones(y.shape, dtype=bool))
                    P = Vs * a[:, None] + bb[:, None]
                elif kind == "u2":
                    W, B = _wb_arrays(w, b, self.wf, self.bf)
                    z, m = inverse_unary(u, (y - B) / W)
                    m = m & (np.abs(np.broadcast_to(W, y.shape)) > 1e-3)
                    if np.count_nonzero(m) < 8:
                        continue
                    a, bb = _row_ls(Vs, z, m)
                    P = apply_epi(epi, Vs, inp, alpha=a[:, None], beta=bb[:, None])
                elif kind == "plain":
                    W, B = _wb_arrays(w, b, self.wf, self.bf)
                    P = Vs * W + B
                else:
                    W, B = _wb_arrays(w, b, self.wf, self.bf)
                    t = (y - B) / W
                    if kind == "xu":
                        t = t / self.xf
                    z, m = inverse_unary(u, t)
                    m = m & (np.abs(np.broadcast_to(W, y.shape)) > 1e-3)
                    if kind == "xu":
                        m = m & (np.abs(self.xf) > 1e-3)
                    if np.count_nonzero(m) < 8:
                        continue
                    zm = np.where(m, z, 0.0)
                    Vm = np.where(m[None, :], Vs, 0.0)
                    den = np.einsum("ij,ij->i", Vm, Vm)
                    a = np.where(den > 0, (Vm @ zm) / np.where(den > 0, den, 1.0), 0.0)
                    P = apply_epi(epi, Vs, inp, alpha=a[:, None])
                nerr = np.abs(P - y[None, :]) / allow[None, :]
                err = np.max(nerr, axis=1)
                if np.any(has_eps[rows]) and np.any(self.big):
                    err = np.where(has_eps[rows], np.max(nerr[:, self.big], axis=1), err)
            ok = np.nonzero(err <= 1.0)[0]
            for i in ok:
                hits.append(Candidate(trees[rows[i]], epi, score=float(err[i])))
        lin_rows = np.nonzero(~has_eps)[0]
        if lin_rows.size:
            hits.extend(self._screen_lin2(trees, V[lin_rows], lin_rows))
        return hits

    def _screen_lin2(self, trees, Vs, rows) -> list[Candidate]:
        y, allow = self.y, self.allowed_loose
        out: list[Candidate] = []
        wt = 1.0 / (LOOSE_ATOL + LOOSE_RTOL * np.abs(y))
        for name, bf in self.basis:
            with np.errstate(all="ignore"):
                A0, A1 = Vs * wt, (bf * wt)[None, :]
                A2 = wt[None, :]
                yw = y * wt
                s00 = np.einsum("ij,ij->i", A0, A0)
                s01 = A0 @ A1[0]
                s02 = A0 @ A2[0]
                s11 = float(A1[0] @ A1[0])
                s12 = float(A1[0] @ A2[0])
                s22 = float(A2[0] @ A2[0])
                n = len(rows)
                M = np.empty((n, 3, 3))
                M[:, 0, 0], M[:, 0, 1], M[:, 0, 2] = s00, s01, s02
                M[:, 1, 0], M[:, 1, 1], M[:, 1, 2] = s01, s11, s12
                M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = s02, s12, s22
                rhs = np.stack([A0 @ yw, np.full(n, float(A1[0] @ yw)), np.full(n, float(A2[0] @ yw))], axis=1)
                tr = np.trace(M, axis1=1, axis2=2)
                M += (1e-12 * tr)[:, None, None] * np.eye(3)[None]
                ok_m = np.isfinite(M).all(axis=(1, 2)) & np.isfinite(rhs).all(axis=1)
                M[~ok_m] = np.eye(3)
                rhs[~ok_m] = 0.0
                coef = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]
                P = Vs * coef[:, 0:1] + bf[None, :] * coef[:, 1:2] + coef[:, 2:3]
                err = np.max(np.abs(P - y[None, :]) / allow[None, :], axis=1)
            good = (err <= 1.0) & ok_m & (np.abs(coef[:, 1]) > 1e-9)
            for i in np.nonzero(good)[0]:
                out.append(Candidate(trees[rows[i]], ("lin2", name, "1", "0"), score=float(err[i])))
        return out

    def run(self) -> tuple[list[Candidate], dict]:
        t0 = time.monotonic()
        caps = self.caps
        stages = stages_for(self.inputs)
        memos = [dict() for _ in self.probes]
        stress_memo: dict = {}
        seen: set[bytes] = set()
        frontier: list[tuple] = []
        hits: list[Candidate] = []
        pend_t: list[tuple] = []
        pend_v: list[np.ndarray] = []

        def flush():
            if pend_t:
                hits.extend(self.screen(list(pend_t), np.stack(pend_v)))
                pend_t.clear()
                pend_v.clear()

        def consider(t, keep: bool, memo_list) -> tuple | None:
            if tree_ops(t) > caps.max_nodes or tree_depth(t) > caps.max_depth:
                return None
            v = self.value(t, memo_list)
            if v is None:
                return None
            has_eps = contains_eps(t)
            key = _sig_key(v, has_eps) + self.stress_mask(t, stress_memo if keep else _Chain(stress_memo))
            if key in seen:
                return None
            seen.add(key)
            self.count += 1
            if has_eps:
                v = self.value(t, [_EpsFree(m) for m in memos], EPS_SCREEN)
                if v is None:
                    return t if keep else None
            pend_t.append(t)
            pend_v.append(v)
            if len(pend_t) >= 2048:
                flush()
            return t if keep else None

        for t in roots_for(self.inputs):
            r = consider(t, True, memos)
            if r is not None:
                frontier.append(r)
        per_level = [len(frontier)]
        for level in range(1, caps.levels + 1):
            last = level == caps.levels
            nxt: list[tuple] = []
            if last:
                minor = roots_for(self.inputs)[2:]
                frontier = sorted((t for t in frontier if not any(_contains(t, m) for m in minor)), key=tree_ops)
            for t in frontier:
                for _, fn in stages:
                    if self.count >= caps.max_candidates or time.monotonic() - t0 > caps.enum_seconds:
                        self.truncated = True
                        break
                    nt = fn(t)
                    if last:
                        consider(nt, False, [_Chain(base) for base in memos])
                    else:
                        r = consider(nt, True, memos)
                        if r is not None:
                            nxt.append(r)
                if self.truncated:
                    break
            per_level.append(len(nxt) if not last else self.count - sum(per_level))
            frontier = nxt
            if self.truncated:
                break
        flush()
        best: dict[tuple, Candidate] = {}
        for h in hits:
            k = (h.tree, h.epi)
            if k not in best or h.score < best[k].score:
                best[k] = h
        ranked = sorted(best.values(), key=lambda c: (tree_ops(c.tree) + epi_ops(c.epi), c.score))
        stats = {"enumerated": self.count, "per_level": per_level, "truncated": self.truncated, "seconds": round(time.monotonic() - t0, 3), "loose_hits": len(ranked)}
        return ranked[: caps.shortlist], stats


class _Chain(dict):
    def __init__(self, base: dict):
        super().__init__()
        self._base = base

    def __contains__(self, k):
        return dict.__contains__(self, k) or k in self._base

    def __getitem__(self, k):
        if dict.__contains__(self, k):
            return dict.__getitem__(self, k)
        return self._base[k]


class _EpsFree(_Chain):
    def __contains__(self, k):
        return dict.__contains__(self, k) or (not contains_eps(k) and k in self._base)

    def __getitem__(self, k):
        if dict.__contains__(self, k):
            return dict.__getitem__(self, k)
        return self._base[k]


def _contains(t, sub) -> bool:
    if t == sub:
        return True
    if t[0] in ("in", "c", "eps"):
        return False
    return any(_contains(a, sub) for a in t[1:])


def predict(c: Candidate, inp: dict, memo: dict | None = None) -> np.ndarray:
    with np.errstate(all="ignore"):
        m = {} if memo is None else memo
        if c.params is not None:
            inp = dict(inp, __params=c.params)
            m = {}
        core = np.broadcast_to(ev(c.tree, inp, c.eps or 0.0, m), inp["x"].shape)
        if c.epi[0] == "lin2":
            basis = np.broadcast_to(ev(basis_for(tuple(inp))[c.epi[1]], inp, 0.0, {}), inp["x"].shape)
            return core * c.alpha + basis * c.gamma + c.beta
        return np.broadcast_to(apply_epi(c.epi, core, inp, alpha=c.alpha, beta=c.beta), inp["x"].shape)


def norm_err(pred: np.ndarray, y: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        fy = np.isfinite(y)
        if not np.all(fy):
            if np.any(np.isfinite(pred) & ~fy) or np.any(~np.isfinite(pred) & fy):
                return math.inf
            nf = ~fy
            if np.any(np.isnan(pred[nf]) != np.isnan(y[nf])) or np.any(np.sign(np.nan_to_num(pred[nf], nan=0.0)) != np.sign(np.nan_to_num(y[nf], nan=0.0))):
                return math.inf
            if not np.any(fy):
                return 0.0
            return float(np.max(np.abs(pred[fy] - y[fy]) / (ATOL + RTOL * np.abs(y[fy]))))
        if not np.all(np.isfinite(pred)):
            return math.inf
        return float(np.max(np.abs(pred - y) / (ATOL + RTOL * np.abs(y))))


def worst(pred: np.ndarray, y: np.ndarray) -> dict:
    with np.errstate(all="ignore"):
        n = np.abs(pred - y) / (ATOL + RTOL * np.abs(y))
    n = np.where(np.isfinite(n), n, np.inf)
    i = int(np.argmax(n))
    idx = [int(v) for v in np.unravel_index(i, y.shape)]
    return {"index": idx, "expected": float(y.flat[i]), "predicted": float(pred.flat[i]) if np.isfinite(pred.flat[i]) else str(pred.flat[i]), "norm_error": float(n.flat[i])}


def _obs_error(c: Candidate, obs: list[Obs], memos: list[dict] | None = None) -> float:
    e = 0.0
    for k, o in enumerate(obs):
        p = predict(c, o.inputs, None if memos is None else memos[k])
        if o.outputs is None:
            if np.all(np.isfinite(p)):
                return math.inf
            continue
        e = max(e, norm_err(p, o.outputs["out"]))
        if e == math.inf:
            return e
    return e


def _fit_inverse(c: Candidate, obs: list[Obs]) -> Candidate:
    use = [o for o in obs if o.outputs is not None]
    cores = []
    for o in use:
        with np.errstate(all="ignore"):
            cores.append(np.broadcast_to(ev(c.tree, o.inputs, 0.0, {}), o.inputs["x"].shape))
    a0 = fit_alpha_inverse(c.epi, cores, [o.outputs["out"] for o in use], [o.inputs for o in use])
    if a0 == 0.0 or not math.isfinite(a0):
        c.alpha, c.score = 0.0, math.inf
        return c

    def f(a: float) -> float:
        c.alpha = a
        return _obs_error(c, obs)

    lo, hi = sorted((a0 * 0.97, a0 * 1.03))
    for _ in range(50):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) <= f(m2):
            hi = m2
        else:
            lo = m1
    best = 0.5 * (lo + hi)
    v0, v1 = f(a0), f(best)
    c.alpha = best if v1 <= v0 else a0
    c.score = min(v0, v1)
    return c


def _fit_ab_exact(c: Candidate, obs: list[Obs]) -> Candidate:
    rows, rhs = [], []
    for o in obs:
        if o.outputs is None:
            continue
        y = o.outputs["out"]
        with np.errstate(all="ignore"):
            core = np.broadcast_to(ev(c.tree, o.inputs, 0.0, {}), y.shape)
        m = np.isfinite(y) & np.isfinite(core)
        wt = 1.0 / (ATOL + RTOL * np.abs(y[m]))
        rows.append(np.stack([core[m] * wt, wt], axis=1))
        rhs.append(y[m] * wt)
    try:
        coef = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
    except (np.linalg.LinAlgError, ValueError):
        c.score = math.inf
        return c
    c.alpha, c.beta = float(coef[0]), float(coef[1])
    c.score = _obs_error(c, obs) if np.all(np.isfinite(coef)) else math.inf
    return c


def _fit_two(c: Candidate, obs: list[Obs]) -> Candidate:
    if norm_epi(c.epi)[0] == "ab":
        return _fit_ab_exact(c, obs)
    use = [o for o in obs if o.outputs is not None]
    cores = []
    for o in use:
        with np.errstate(all="ignore"):
            cores.append(np.broadcast_to(ev(c.tree, o.inputs, 0.0, {}), o.inputs["x"].shape))
    a, b = fit_ab_inverse(c.epi, cores, [o.outputs["out"] for o in use], [o.inputs for o in use])
    if a == 0.0 or not (math.isfinite(a) and math.isfinite(b)):
        c.alpha, c.beta, c.score = 0.0, 0.0, math.inf
        return c

    def f(aa: float, bb: float) -> float:
        c.alpha, c.beta = aa, bb
        return _obs_error(c, obs)

    best = (f(a, b), a, b)
    for _ in range(2):
        _, a, b = best
        lo, hi = sorted((a * 0.98, a * 1.02))
        for _ in range(40):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if f(m1, b) <= f(m2, b):
                hi = m2
            else:
                lo = m1
        a2 = 0.5 * (lo + hi)
        d = 0.02 * abs(b) + 1e-6
        lo, hi = b - d, b + d
        for _ in range(40):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if f(a2, m1) <= f(a2, m2):
                hi = m2
            else:
                lo = m1
        b2 = 0.5 * (lo + hi)
        v = f(a2, b2)
        if v < best[0]:
            best = (v, a2, b2)
    c.score, c.alpha, c.beta = best
    return c


def _fit_lin2(c: Candidate, obs: list[Obs]) -> Candidate:
    rows, rhs = [], []
    for o in obs:
        if o.outputs is None:
            continue
        y = o.outputs["out"]
        with np.errstate(all="ignore"):
            core = np.broadcast_to(ev(c.tree, o.inputs, 0.0, {}), y.shape)
            basis = np.broadcast_to(ev(basis_for(tuple(o.inputs))[c.epi[1]], o.inputs, 0.0, {}), y.shape)
        m = np.isfinite(y) & np.isfinite(core) & np.isfinite(basis)
        wt = 1.0 / (ATOL + RTOL * np.abs(y[m]))
        rows.append(np.stack([core[m] * wt, basis[m] * wt, wt], axis=1))
        rhs.append(y[m] * wt)
    if not rows:
        c.score = math.inf
        return c
    A, bvec = np.concatenate(rows), np.concatenate(rhs)
    try:
        coef = np.linalg.lstsq(A, bvec, rcond=None)[0]
    except np.linalg.LinAlgError:
        c.score = math.inf
        return c
    c.alpha, c.gamma, c.beta = (float(v) for v in coef)
    c.score = _obs_error(c, obs) if all(math.isfinite(v) for v in coef) else math.inf
    return c


def snap_constants(c: Candidate, obs: list[Obs]) -> Candidate:
    for name in ("alpha", "beta", "gamma"):
        v = getattr(c, name)
        if v is None or not math.isfinite(v):
            continue
        target = round(v * 2.0) / 2.0
        if target != v and abs(target - v) <= 1e-6 * max(1.0, abs(target)):
            setattr(c, name, target)
            score = _obs_error(c, obs)
            if score <= max(c.score, 1e-12) * 1.0001 or score <= 0.5:
                c.score = score
                c.unsnapped = dict(c.unsnapped or {}, **{name: v})
            else:
                setattr(c, name, v)
    return c


def fit(c: Candidate, obs: list[Obs]) -> Candidate:
    if c.params is not None:
        from rek.v2.param import refit
        return refit(c, obs)
    if c.epi[0] == "lin2":
        return snap_constants(_fit_lin2(c, obs), obs)
    if norm_epi(c.epi)[0] in ("ab", "u2"):
        return snap_constants(_fit_two(c, obs), obs)
    if norm_epi(c.epi)[0] in ("u", "xu"):
        return snap_constants(_fit_inverse(c, obs), obs)
    if norm_epi(c.epi)[0] in ("alpha", "beta"):
        num = den = 0.0
        vals = []
        for o in obs:
            if o.outputs is None:
                continue
            with np.errstate(all="ignore"):
                core = np.broadcast_to(ev(c.tree, o.inputs, 0.0, {}), o.inputs["x"].shape)
            vals.append((core, o.outputs["out"]))
        if norm_epi(c.epi)[0] == "alpha":
            num = sum(float(np.sum(v * y / (ATOL + RTOL * np.abs(y)) ** 2)) for v, y in vals)
            den = sum(float(np.sum(v * v / (ATOL + RTOL * np.abs(y)) ** 2)) for v, y in vals)
            c.alpha = num / den if den > 0 and math.isfinite(num) and math.isfinite(den) else 0.0
        else:
            diffs = np.concatenate([np.ravel(y - v) for v, y in vals])
            c.beta = float(0.5 * (np.max(diffs) + np.min(diffs))) if diffs.size and np.all(np.isfinite(diffs)) else 0.0
        c.score = _obs_error(c, obs)
        return c
    if not c.has_eps():
        c.score = _obs_error(c, obs)
        return c
    stable = [_stable_memo(c.tree, o.inputs) for o in obs]

    def f(le: float) -> float:
        c.eps = 10.0 ** le
        return _obs_error(c, obs, [dict(s) for s in stable])

    grid = np.linspace(EPS_LOG_LO, EPS_LOG_HI, 110)
    vals = np.array([f(le) for le in grid])
    order = np.argsort(vals)[:3]
    best_le, best_v = float(grid[order[0]]), float(vals[order[0]])
    step = grid[1] - grid[0]
    for i in order:
        lo, hi = grid[i] - step, grid[i] + step
        for _ in range(40):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if f(m1) <= f(m2):
                hi = m2
            else:
                lo = m1
        le = 0.5 * (lo + hi)
        v = f(le)
        if v < best_v:
            best_le, best_v = le, v
    c.eps = 10.0 ** best_le
    c.score = best_v
    return c


def _stable_memo(t, inp) -> dict:
    memo: dict = {}

    def walk(s):
        if contains_eps(s):
            for a in s[1:]:
                walk(a)
            return
        with np.errstate(all="ignore"):
            ev(s, inp, 0.0, memo)

    walk(t)
    return memo


def eps_interval(c: Candidate, obs: list[Obs]) -> list[float] | None:
    if c.eps is None:
        return None
    base = math.log10(c.eps)
    stable = [_stable_memo(c.tree, o.inputs) for o in obs]

    def ok(le: float) -> bool:
        c.eps = 10.0 ** le
        return _obs_error(c, obs, [dict(s) for s in stable]) <= 1.0

    bounds = []
    for sign in (-1.0, 1.0):
        good, step = 0.0, 1e-7
        while step < 4.0 and ok(base + sign * step):
            good, step = step, step * 2.0
        bad = step
        for _ in range(30):
            mid = 0.5 * (good + bad)
            if ok(base + sign * mid):
                good = mid
            else:
                bad = mid
        bounds.append(base + sign * good)
    c.eps = 10.0 ** base
    return [10.0 ** bounds[0], 10.0 ** bounds[1]]


def _inputs_of(t) -> set:
    if t[0] == "in":
        return {t[1]}
    if t[0] in ("c", "eps", "p"):
        return set()
    out: set = set()
    for a in t[1:]:
        out |= _inputs_of(a)
    return out


def to_graph(c: Candidate, residual: tuple | None) -> tuple[IR.Graph, dict]:
    g = IR.Graph()

    def build(t):
        op = t[0]
        if op == "in":
            return g.input(t[1])
        if op == "c":
            return g.const(t[1])
        if op == "eps":
            return g.const(float(c.eps))
        if op == "p":
            return g.const(float(c.params[t[1]]))
        if op in IR.UNARY:
            return g.unary(op, build(t[1]))
        if op in IR.REDUCE:
            return g.reduce(op, build(t[1]))
        return g.binary(op, build(t[1]), build(t[2]))

    core = build(c.tree)
    kind, u, w, b = norm_epi(c.epi)
    if kind == "lin2":
        bnode = build(basis_for(("x", "r", "w", "b"))[u])
        out = g.binary("add", g.binary("mul", core, g.const(c.alpha)), g.binary("mul", bnode, g.const(c.gamma)))
        if c.beta != 0.0:
            out = g.binary("add", out, g.const(c.beta))
    elif kind == "alpha":
        out = g.binary("mul", core, g.const(c.alpha))
    elif kind == "beta":
        out = g.binary("add", core, g.const(c.beta))
    else:
        out = core
        if kind == "ab":
            out = g.binary("add", g.binary("mul", core, g.const(c.alpha)), g.const(c.beta))
        if kind == "u2":
            out = g.binary("add", g.binary("mul", core, g.const(c.alpha)), g.const(c.beta))
            if u is not None:
                out = g.unary(u, out)
        if kind in ("u", "xu"):
            out = g.unary(u, g.binary("mul", core, g.const(c.alpha)))
            if kind == "xu":
                out = g.binary("mul", g.input("x"), out)
        if w == "w":
            out = g.binary("mul", out, g.input("w"))
        elif w == "1pw":
            out = g.binary("mul", out, g.binary("add", g.input("w"), g.const(1.0)))
        if b == "b":
            out = g.binary("add", out, g.input("b"))
    roots = {"out": out}
    if residual is not None:
        roots["residual"] = build(residual)
    return g, roots

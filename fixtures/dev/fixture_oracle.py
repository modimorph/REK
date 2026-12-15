"""In-process public development oracle with scalar math.fsum reference formulas, public labels and the same client API and per-target caps as the real oracle; dev only, never final evidence."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from rek.contracts import ELEMENT_CAP, QUERY_CAP, SOLVER_SECONDS_CAP, ContractError, validate_matrix

CASES_PATH = Path(__file__).resolve().parent / "cases.json"


class FixtureQueryError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["cases"]


def _row_norm(kind: str, row: list[float], eps: float) -> list[float]:
    n = len(row)
    if kind == "layer":
        mu = math.fsum(row) / n
        cen = [v - mu for v in row]
        var = math.fsum(c * c for c in cen) / n
        d = math.sqrt(var + eps)
        return [c / d for c in cen]
    sq = math.fsum(v * v for v in row)
    if kind == "rms":
        d = math.sqrt(sq / n + eps)
    elif kind == "l2":
        d = math.sqrt(sq + eps)
    elif kind == "rms_out":
        d = math.sqrt(sq / n) + eps
    else:
        raise ValueError(kind)
    return [v / d for v in row]


def _row_softmax(row: list[float]) -> list[float]:
    m = max(row)
    e = [math.exp(v - m) for v in row]
    s = math.fsum(e)
    return [v / s for v in e]


def _silu(v: float) -> float:
    if v >= 0:
        return v / (1.0 + math.exp(-v))
    ev = math.exp(v)
    return v * ev / (1.0 + ev)


def _gelu_exact(v: float) -> float:
    return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


def _gelu_tanh(v: float) -> float:
    return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v ** 3)))


def reference(case: dict, x: np.ndarray) -> np.ndarray:
    rows = [[float(v) for v in r] for r in np.asarray(x, dtype=np.float32)]
    fam = case.get("family")
    ctrl = case.get("control")
    out: list[list[float]] = []
    for row in rows:
        if case["kind"] == "family" and fam in ("rms", "layer", "l2", "rms_out"):
            out.append(_row_norm(fam, row, case["epsilon"]))
        elif fam == "softmax" and case["kind"] == "family":
            out.append(_row_softmax(row))
        elif fam == "silu" and case["kind"] == "family":
            out.append([_silu(v) for v in row])
        elif fam == "gelu_exact" and case["kind"] == "family":
            out.append([_gelu_exact(v) for v in row])
        elif fam == "gelu_tanh" and case["kind"] == "family":
            out.append([_gelu_tanh(v) for v in row])
        elif ctrl == "reverse":
            out.append(row[::-1])
        elif ctrl == "affine":
            out.append([case["slope"] * v + case["offset"] for v in row])
        elif ctrl == "square":
            out.append([v * v for v in row])
        elif ctrl == "gain_norm":
            out.append([case["gain"] * v for v in _row_norm("layer", row, case["epsilon"])])
        elif ctrl == "corrupt_coordinate":
            out.append(_row_norm(case["family"], row, case["epsilon"]))
        else:
            raise ValueError(f"unknown case {case}")
    y = np.array(out, dtype=np.float64)
    if ctrl == "corrupt_coordinate":
        y[0, y.shape[1] // 2] += case["delta"]
    return np.ascontiguousarray(y.astype(np.float32))


class FixtureOracle:
    def __init__(self, cases: list[dict] | None = None, seed: int = 0, shuffle: bool = False,
                 query_cap: int = QUERY_CAP, element_cap: int = ELEMENT_CAP, seconds_cap: float = SOLVER_SECONDS_CAP):
        cases = load_cases() if cases is None else cases
        ids = ["dev-" + hashlib.sha256(f"{seed}|{i}|{c['case']}".encode()).hexdigest()[:12] for i, c in enumerate(cases)]
        pairs = list(zip(ids, cases))
        if shuffle:
            order = np.random.default_rng(seed).permutation(len(pairs))
            pairs = [pairs[i] for i in order]
        self._cases = dict(pairs)
        self._order = [p[0] for p in pairs]
        self.query_cap, self.element_cap, self.seconds_cap = query_cap, element_cap, seconds_cap
        self._state = {tid: {"queries": 0, "elements": 0, "t0": None, "seen": {}} for tid in self._order}

    def list_targets(self) -> list[str]:
        return list(self._order)

    def describe(self, tid: str) -> dict:
        if tid not in self._cases:
            raise FixtureQueryError("rejected")
        return {"dtype": "float32", "rank": 2, "layout": "C", "rows": [1, 64], "width": [1, 4096],
                "abs_bound": 4096.0, "axis": -1, "output": "same-shape-float32",
                "caps": {"queries": self.query_cap, "elements": self.element_cap, "seconds": self.seconds_cap}}

    def case_of(self, tid: str) -> dict:
        return dict(self._cases[tid])

    def usage(self, tid: str) -> dict:
        st = self._state[tid]
        return {"queries": st["queries"], "elements": st["elements"]}

    def query(self, tid: str, x: np.ndarray, request_id: str) -> np.ndarray:
        if tid not in self._cases:
            raise FixtureQueryError("rejected")
        st = self._state[tid]
        digest = hashlib.sha256(x.tobytes()).hexdigest() if isinstance(x, np.ndarray) else ""
        if request_id in st["seen"]:
            old_digest, old_y = st["seen"][request_id]
            if old_digest != digest:
                raise FixtureQueryError("integrity")
            return old_y.copy()
        now = time.monotonic()
        if st["t0"] is None:
            st["t0"] = now
        if st["queries"] >= self.query_cap or now - st["t0"] > self.seconds_cap:
            raise FixtureQueryError("budget_exhausted")
        st["queries"] += 1
        try:
            validate_matrix(x)
        except ContractError:
            raise FixtureQueryError("rejected") from None
        if st["elements"] + x.size > self.element_cap:
            raise FixtureQueryError("budget_exhausted")
        st["elements"] += int(x.size)
        y = reference(self._cases[tid], x)
        st["seen"][request_id] = (digest, y)
        return y.copy()

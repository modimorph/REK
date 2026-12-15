"""Discovery loop (SPEC 9.1) with fixed, active (9.4) and coarse-grid probe policies, reserved confirmation probes, client-side budget limits and the sealed prediction record."""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from rek.contracts import (
    ELEMENT_CAP,
    FAMILIES,
    NORM_FAMILIES,
    QUERY_CAP,
    SOLVER_SECONDS_CAP,
    TOLERANCES,
    canonical_json,
    framed_digest,
    make_ir,
    sha256_hex,
)

from . import fit as fitmod
from . import models
from .probes import Probe, build_bank, build_confirmations, check_probe

POLICIES = ("active", "fixed", "grid")
CONFIRM_SLOTS = 2
MAX_SPREAD = 0.02
MIN_WIDE_WIDTHS = 2
MIN_DECADES = 3
SIM_CAP = 64
DEFAULT_EPS_POINTS = (1e-7, 1e-5, 1e-3)


def solver_hash() -> str:
    here = Path(__file__).resolve().parent
    parts = []
    for p in sorted(here.glob("*.py")):
        parts.append(p.name.encode())
        parts.append(p.read_bytes())
    return framed_digest("rek.solver/1", parts)


def request_id(tid: str, step: int) -> str:
    return "rq-" + hashlib.sha256(f"rek.req/1|{tid}|{step}".encode()).hexdigest()[:24]


class Coverage:
    def __init__(self) -> None:
        self.widths: set[int] = set()
        self.decades: set[int] = set()

    def gain(self, x: np.ndarray) -> int:
        w, d = self._of(x)
        return len(w - self.widths) + len(d - self.decades)

    def add(self, x: np.ndarray) -> None:
        w, d = self._of(x)
        self.widths |= w
        self.decades |= d

    @staticmethod
    def _of(x: np.ndarray) -> tuple[set[int], set[int]]:
        if x.shape[1] < 2:
            return set(), set()
        rms = np.sqrt(np.mean(models.as64(x) ** 2, axis=1))
        decades = {int(math.floor(math.log10(v))) for v in rms if v > 0}
        return {int(x.shape[1])}, decades

    def met(self) -> bool:
        return len(self.widths) >= MIN_WIDE_WIDTHS and len(self.decades) >= MIN_DECADES


class _Stop(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


class Solver:
    def __init__(self, client, tid: str, policy: str, seed: int, bank, confirmations,
                 query_cap: int, element_cap: int, seconds_cap: float):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        self.client, self.tid, self.policy, self.seed = client, tid, policy, seed
        self.mode = "grid" if policy == "grid" else "continuous"
        self.bank: list[Probe] = list(bank if bank is not None else build_bank(seed))
        self.confirm: list[Probe] = list(confirmations if confirmations is not None else build_confirmations(seed))
        for p in self.bank + self.confirm:
            check_probe(p)
        self.query_cap, self.element_cap, self.seconds_cap = query_cap, element_cap, seconds_cap
        self.t0 = time.monotonic()
        self.queries = 0
        self.elements = 0
        self.step = 0
        self.obs: list[tuple[np.ndarray, np.ndarray]] = []
        self.meta: list[dict] = []
        self.used: set[int] = set()
        self.confirm_next = 0
        self.survivors: list[str] = list(FAMILIES)
        self.fits: dict[str, fitmod.FitResult] = {}
        self.rejected: list[dict] = []
        self.coverage = Coverage()
        self.log: list[dict] = []
        self.confirm_log: list[dict] = []
        self.cache: dict = {}

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def check_time(self) -> None:
        if self.elapsed() > self.seconds_cap:
            raise _Stop("timeout", "solver_seconds_cap")

    def query(self, probe: Probe) -> np.ndarray:
        self.check_time()
        if self.queries + 1 > self.query_cap:
            raise _Stop("ambiguous", "query_cap")
        if self.elements + probe.elements > self.element_cap:
            raise _Stop("ambiguous", "element_cap")
        rid = request_id(self.tid, self.step)
        self.queries += 1
        self.elements += probe.elements
        try:
            y = self.client.query(self.tid, probe.x, rid)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code == "budget_exhausted":
                raise _Stop("budget", "oracle_budget_exhausted") from None
            if code in ("integrity", "rejected"):
                raise _Stop("invalid_response", f"oracle_{code}") from None
            raise _Stop("internal_error", f"client_error:{type(exc).__name__}") from None
        if not isinstance(y, np.ndarray) or y.dtype != np.float32 or y.shape != probe.x.shape or not np.all(np.isfinite(y)):
            raise _Stop("invalid_response", "malformed_oracle_output")
        y = np.ascontiguousarray(y)
        self.obs.append((probe.x, y))
        self.meta.append({"request_id": rid, "step": self.step, "probe": probe.name, "role": probe.role,
                          "shape": probe.shape, "input_sha256": sha256_hex(probe.x.tobytes()),
                          "output_sha256": sha256_hex(y.tobytes())})
        self.coverage.add(probe.x)
        self.step += 1
        return y

    def refit(self) -> list[str]:
        dropped = []
        for fam in list(self.survivors):
            r = fitmod.fit_family(fam, self.obs, self.mode)
            self.fits[fam] = r
            if not r.ok:
                self.survivors.remove(fam)
                ce = dict(r.counterexample)
                if ce:
                    ce["request_id"] = self.meta[ce["observation"]]["request_id"]
                self.rejected.append({"family": fam, "reason": "residual_mismatch", "rejected_at_step": self.step - 1,
                                      "max_norm_error": float(r.objective), "fit_method": r.method,
                                      "counterexample": ce})
                dropped.append(fam)
        return dropped

    def ready(self, fam: str) -> bool:
        r = self.fits.get(fam)
        if r is None or not r.ok or not self.coverage.met():
            return False
        return fam not in NORM_FAMILIES or r.spread <= MAX_SPREAD

    def candidate_points(self) -> list[tuple[str, float | None]]:
        pts: list[tuple[str, float | None]] = []
        for fam in self.survivors:
            if fam not in NORM_FAMILIES:
                pts.append((fam, None))
                continue
            r = self.fits.get(fam)
            vals = [r.estimate, r.lo, r.hi] if (r is not None and r.ok and r.lo is not None) else list(DEFAULT_EPS_POINTS)
            for v in sorted(set(float(v) for v in vals)):
                pts.append((fam, v))
        return pts

    def predicted(self, probe: Probe, fam: str, eps: float | None) -> np.ndarray:
        key = (probe.index, fam, eps)
        if key not in self.cache:
            self.cache[key] = models.round32(models.predict64(fam, probe.x, eps))
        return self.cache[key]

    def separation(self, probe: Probe, pts) -> int:
        atol, rtol = TOLERANCES["fit"]
        preds = [self.predicted(probe, f, e) for f, e in pts]
        count = 0
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                a, b = preds[i], preds[j]
                if np.any(np.abs(a - b) > 2 * atol + rtol * (np.abs(a) + np.abs(b))):
                    count += 1
        return count

    def affordable(self) -> list[Probe]:
        reserve_e = sum(p.elements for p in self.confirm[self.confirm_next:self.confirm_next + CONFIRM_SLOTS])
        return [p for p in self.bank if p.index not in self.used
                and self.elements + p.elements + reserve_e <= self.element_cap]

    def choose(self) -> Probe | None:
        if self.queries >= self.query_cap - CONFIRM_SLOTS:
            return None
        avail = self.affordable()
        if not avail:
            return None
        if self.policy in ("fixed", "grid"):
            choice = avail[0]
            self.log.append({"step": self.step, "probe": choice.name, "rule": "bank_order", "elements": choice.elements})
            return choice
        pts = self.candidate_points()
        sims = avail[:SIM_CAP]
        scored = [(-self.separation(p, pts), -self.coverage.gain(p.x), p.elements, p.index, p) for p in sims]
        need_cov = not self.coverage.met()
        one_ready = len(self.survivors) == 1 and self.fits.get(self.survivors[0]) is not None and \
            (self.survivors[0] not in NORM_FAMILIES or self.fits[self.survivors[0]].spread <= MAX_SPREAD)
        if one_ready and need_cov:
            best = min(scored, key=lambda s: (s[1], s[2], s[3]))
            rule = "coverage"
        else:
            best = min(scored, key=lambda s: (s[0], s[2], s[3]))
            rule = "separation"
            if best[0] == 0:
                cov = [s for s in scored if s[1] < 0]
                best = min(cov, key=lambda s: (s[1], s[2], s[3])) if cov else min(scored, key=lambda s: s[3])
                rule = "no_separation_fallback"
        self.log.append({"step": self.step, "probe": best[4].name, "rule": rule, "separation": -best[0],
                         "elements": best[4].elements, "candidates": len(pts)})
        return best[4]

    def confirm_and_accept(self, fam: str) -> bool:
        if self.confirm_next + CONFIRM_SLOTS > len(self.confirm):
            raise _Stop("abstained", "confirmations_exhausted")
        if self.queries + CONFIRM_SLOTS > self.query_cap:
            raise _Stop("abstained", "no_budget_for_confirmation")
        eps = self.fits[fam].estimate
        passed = True
        for p in self.confirm[self.confirm_next:self.confirm_next + CONFIRM_SLOTS]:
            self.confirm_next += 1
            y = self.query(p)
            ok, obj, ce = fitmod.check_fit(fam, [(p.x, y)], eps)
            self.confirm_log.append({"probe": p.name, "family": fam, "epsilon": eps, "pass": ok,
                                     "max_norm_error": float(obj)})
            passed = passed and ok
        self.refit()
        return passed and fam in self.survivors and self.fits[fam].ok and \
            (fam not in NORM_FAMILIES or self.fits[fam].spread <= MAX_SPREAD)

    def run(self) -> tuple[str, str, str | None]:
        while True:
            self.check_time()
            if not self.survivors:
                return "abstained", "no_family_fits", None
            if len(self.survivors) == 1 and self.ready(self.survivors[0]):
                fam = self.survivors[0]
                if self.confirm_and_accept(fam):
                    return "identified", "confirmed", fam
                continue
            probe = self.choose()
            if probe is None:
                break
            self.used.add(probe.index)
            self.query(probe)
            dropped = self.refit()
            if self.log:
                self.log[-1]["eliminated"] = dropped
        return self.unresolved()

    def unresolved(self) -> tuple[str, str, str | None]:
        if not self.survivors:
            return "abstained", "no_family_fits", None
        if len(self.survivors) > 1:
            return "ambiguous", "budget_cannot_separate", None
        fam = self.survivors[0]
        r = self.fits[fam]
        if fam in NORM_FAMILIES and r.spread > MAX_SPREAD:
            return "ambiguous", "parameter_unresolved", None
        if self.coverage.met():
            return "abstained", "unconfirmed", None
        return "abstained", "coverage_unmet", None


def _interval(r: fitmod.FitResult) -> dict:
    if r.family not in NORM_FAMILIES or r.lo is None:
        return {}
    return {"epsilon": {"estimate": r.estimate, "lo": r.lo, "hi": r.hi, "relative_spread": r.spread,
                        "kind": "grid_estimate_not_rigorous"}}


def solve(client, tid: str, policy: str = "active", seed: int = 0, *, bank=None, confirmations=None,
          query_cap: int = QUERY_CAP, element_cap: int = ELEMENT_CAP,
          seconds_cap: float = SOLVER_SECONDS_CAP) -> dict:
    s = Solver(client, tid, policy, seed, bank, confirmations, min(query_cap, QUERY_CAP),
               min(element_cap, ELEMENT_CAP), min(seconds_cap, SOLVER_SECONDS_CAP))
    fam = None
    try:
        status, reason, fam = s.run()
    except _Stop as stop:
        status, reason = stop.status, stop.reason
        if status == "budget":
            status, reason2, _ = s.unresolved()
            reason = f"{reason}:{reason2}"
    except Exception as exc:
        status, reason = "internal_error", f"exception:{type(exc).__name__}"
    ir = None
    interval: dict = {}
    if status == "identified":
        r = s.fits[fam]
        ir = make_ir(fam, float(r.estimate) if fam in NORM_FAMILIES else None)
        interval = _interval(r)
    else:
        interval = {"by_family": {f: _interval(s.fits[f]) for f in s.survivors if f in s.fits}}
    least_bad = None
    if status == "abstained" and s.rejected:
        least_bad = min(s.rejected, key=lambda r: r["max_norm_error"])
    residual = {
        "final": s.fits[fam].to_json() if fam else None,
        "surviving": list(s.survivors),
        "per_family_best": {f: float(r.objective) for f, r in sorted(s.fits.items())},
        "counterexample": None if least_bad is None else {"family": least_bad["family"], **least_bad["counterexample"]},
        "confirmations": s.confirm_log,
        "selection_log": s.log,
        "policy": policy,
        "seed": seed,
    }
    pred = {
        "id": tid,
        "status": status,
        "ir_or_null": ir,
        "parameter_interval": interval,
        "observations": s.meta,
        "rejected_alternatives": s.rejected,
        "residual_summary": residual,
        "budget_used": {"queries": s.queries, "elements": s.elements, "seconds": round(s.elapsed(), 6)},
        "stop_reason": reason,
        "solver_hash": solver_hash(),
    }
    canonical_json(pred)
    return pred

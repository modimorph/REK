"""Exhaustive certificate for the emitted v1 CPU source of an elementwise family: every input bit pattern of a domain runs through run(x) and is compared with an independent float64 reference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import types
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from rek.contracts import ABS_BOUND, MAX_ROWS, MAX_WIDTH, TOLERANCES, make_ir
from rek.emit.cpu import render_cpu
from rek.verify.fp import domain_size, domain_values, f32_to_bits, ulp_error
from rek.verify.references import LIMITS, REFERENCES, mp_reference

UNARY_FAMILIES = ("gelu_exact", "gelu_tanh", "silu")
CALL_ELEMENTS = MAX_ROWS * MAX_WIDTH
TASK_ELEMENTS = 1 << 22
SCHEMA = "rek.verify.exhaustive/1"
_METRICS = ("ulp", "ulp_in_contract", "abs", "rel", "rel_normal", "norm_cpu", "norm_cpu_in_contract", "ulp_gt_1_neg_abs_x")
FLT_MIN_NORMAL = 2.0 ** -126


def load_emitted(family: str, epsilon: float | None = None) -> tuple[types.ModuleType, str]:
    src = render_cpu(make_ir(family, epsilon))
    mod = types.ModuleType(f"rek_emitted_{family}")
    exec(compile(src, f"<rek-emitted-cpu-{family}>", "exec"), mod.__dict__)
    return mod, hashlib.sha256(src).hexdigest()


def run_emitted(mod: types.ModuleType, x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for s in range(0, x.size, CALL_ELEMENTS):
        part = x[s:s + CALL_ELEMENTS]
        width = min(MAX_WIDTH, part.size)
        rows = part.size // width
        head = rows * width
        with np.errstate(all="ignore"):
            out[s:s + head] = mod.run(np.ascontiguousarray(part[:head].reshape(rows, width))).reshape(-1)
            if head < part.size:
                out[s + head:s + part.size] = mod.run(np.ascontiguousarray(part[head:].reshape(1, -1))).reshape(-1)
    return out


def _empty_stats() -> dict:
    s = {m: [-math.inf, 0] for m in _METRICS}
    s.update({"count": 0, "finite_inputs": 0, "nan_inputs": 0, "nan_not_propagated": 0,
              "finite_to_nonfinite": 0, "finite_to_nonfinite_example": None,
              "ulp_gt_half": 0, "ulp_gt_1": 0, "norm_cpu_fail": 0, "norm_cpu_fail_in_contract": 0,
              "inf_cases": {}})
    return s


def _take_max(stats: dict, key: str, values: np.ndarray, bits: np.ndarray) -> None:
    if values.size == 0:
        return
    i = int(np.argmax(values))
    v, b = float(values[i]), int(bits[i])
    cur_v, cur_b = stats[key]
    if v > cur_v or (v == cur_v and b < cur_b):
        stats[key] = [v, b]


def chunk_stats(family: str, mod: types.ModuleType, x: np.ndarray) -> dict:
    s = _empty_stats()
    s["count"] = int(x.size)
    bits = f32_to_bits(x)
    out = run_emitted(mod, x)
    nan_in = np.isnan(x)
    s["nan_inputs"] = int(nan_in.sum())
    s["nan_not_propagated"] = int((nan_in & ~np.isnan(out)).sum())
    for label, sel in (("+inf", np.isposinf(x)), ("-inf", np.isneginf(x))):
        if sel.any():
            got = float(out[sel][0])
            want = LIMITS[family][label]
            ok = (got == want and math.copysign(1.0, got) == math.copysign(1.0, want)) if not math.isnan(got) else False
            s["inf_cases"][label] = {"output": repr(got), "limit": repr(want), "matches_limit": bool(ok)}
    fin = np.isfinite(x)
    xf, of, bf = x[fin].astype(np.float64), out[fin], bits[fin]
    s["finite_inputs"] = int(xf.size)
    if xf.size == 0:
        return s
    ref = REFERENCES[family](xf)
    bad = ~np.isfinite(of)
    s["finite_to_nonfinite"] = int(bad.sum())
    if bad.any():
        s["finite_to_nonfinite_example"] = int(bf[np.argmax(bad)])
    o64 = of.astype(np.float64)
    with np.errstate(all="ignore"):
        ulp = ulp_error(of, ref)
        absd = np.abs(o64 - ref)
        rel = np.where(ref != 0.0, absd / np.abs(ref), np.where(absd == 0.0, 0.0, np.inf))
        atol, rtol = TOLERANCES["cpu"]
        norm = absd / (atol + rtol * np.abs(ref))
    inc = np.abs(xf) <= ABS_BOUND
    s["ulp_gt_half"] = int((ulp > 0.5 + 1e-6).sum())
    s["ulp_gt_1"] = int((ulp > 1.0).sum())
    s["norm_cpu_fail"] = int((norm > 1.0).sum())
    s["norm_cpu_fail_in_contract"] = int((norm[inc] > 1.0).sum())
    _take_max(s, "ulp", ulp, bf)
    _take_max(s, "ulp_in_contract", ulp[inc], bf[inc])
    _take_max(s, "abs", absd, bf)
    _take_max(s, "rel", rel, bf)
    normal = np.abs(ref) >= FLT_MIN_NORMAL
    _take_max(s, "rel_normal", rel[normal], bf[normal])
    big = ulp > 1.0
    _take_max(s, "ulp_gt_1_neg_abs_x", -np.abs(xf[big]), bf[big])
    _take_max(s, "norm_cpu", norm, bf)
    _take_max(s, "norm_cpu_in_contract", norm[inc], bf[inc])
    return s


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k in ("count", "finite_inputs", "nan_inputs", "nan_not_propagated", "finite_to_nonfinite",
              "ulp_gt_half", "ulp_gt_1", "norm_cpu_fail", "norm_cpu_fail_in_contract"):
        out[k] = a[k] + b[k]
    for m in _METRICS:
        (va, ba), (vb, bb) = a[m], b[m]
        out[m] = [va, ba] if (va > vb or (va == vb and ba <= bb)) else [vb, bb]
    out["finite_to_nonfinite_example"] = a["finite_to_nonfinite_example"] if a["finite_to_nonfinite_example"] is not None else b["finite_to_nonfinite_example"]
    out["inf_cases"] = {**b["inf_cases"], **a["inf_cases"]}
    return out


_WORKER: dict = {}


def _init_worker(family: str, domain: str) -> None:
    _WORKER["family"], _WORKER["domain"] = family, domain
    _WORKER["mod"], _ = load_emitted(family)


def _task(span: tuple[int, int]) -> dict:
    x = domain_values(_WORKER["domain"], span[0], span[1])
    return chunk_stats(_WORKER["family"], _WORKER["mod"], x)


def _describe(bits: int) -> dict:
    x = float(np.array([bits], dtype=np.uint32).view(np.float32)[0])
    return {"bits": f"0x{bits:08x}", "x": repr(x)}


def certify(family: str, domain: str, workers: int = 0, task_elements: int = TASK_ELEMENTS) -> dict:
    if family not in UNARY_FAMILIES:
        raise ValueError(f"{family} is not a unary family")
    n = domain_size(domain)
    spans = [(s, min(n, s + task_elements)) for s in range(0, n, task_elements)]
    t0 = time.monotonic()
    mod, digest = load_emitted(family)
    if workers <= 1 or len(spans) == 1:
        _init_worker(family, domain)
        parts = [_task(sp) for sp in spans]
    else:
        with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(family, domain)) as pool:
            parts = pool.map(_task, spans, chunksize=1)
    total = parts[0]
    for p in parts[1:]:
        total = merge(total, p)
    elapsed = time.monotonic() - t0
    worst = {}
    for m in _METRICS:
        v, b = total[m]
        if v == -math.inf:
            worst[m] = None
            continue
        entry = {"value": v, **_describe(b)}
        xw = np.array([b], dtype=np.uint32).view(np.float32)
        entry["emitted_output"] = repr(float(run_emitted(mod, xw.copy())[0]))
        entry["reference_float64"] = repr(float(REFERENCES[family](xw.astype(np.float64))[0]))
        entry["reference_mpmath"] = repr(mp_reference(family, float(xw[0]), dps=120))
        worst[m] = entry
    counts = {k: total[k] for k in ("count", "finite_inputs", "nan_inputs", "nan_not_propagated", "finite_to_nonfinite",
                                    "ulp_gt_half", "ulp_gt_1", "norm_cpu_fail", "norm_cpu_fail_in_contract")}
    if total["finite_to_nonfinite_example"] is not None:
        counts["finite_to_nonfinite_example"] = _describe(total["finite_to_nonfinite_example"])
    return {
        "schema": SCHEMA,
        "family": family,
        "domain": domain,
        "domain_size": n,
        "subject": "v1 emitted CPU source: rek.emit.cpu.render_cpu(rek.contracts.make_ir(family))",
        "emitted_source_sha256": digest,
        "reference": "float64, cancellation-free formula (silu, gelu_tanh: x/(1+exp(-t)); gelu_exact: 0.5*x*math.erfc(-x/sqrt2)); worst cases re-checked with mpmath at 120 digits",
        "assumptions": [
            "IEEE 754 binary64 add, mul, div and sqrt as executed by numpy on this machine; libm exp, tanh, erf, erfc of this machine (not correctly rounded, faithful in practice)",
            "the float64 reference is treated as exact; its own error is below 1e-6 float32 ULP except where noted by mpmath",
            "ULP is the float32 ULP of the reference value, with the subnormal ULP 2^-149 as floor",
            "the certificate covers this machine, this numpy build and this emitted source digest only; no compiler or GPU path is covered",
        ],
        "metric_notes": {"rel_normal": "relative error where |reference| >= 2^-126", "ulp_gt_1_neg_abs_x": "value is -|x| of the input closest to zero whose error exceeds 1 ULP (null when none)", "norm_cpu": "|out-ref| / (atol + rtol*|ref|) with the v1 cpu tolerance"},
        "tolerance_cpu": list(TOLERANCES["cpu"]),
        "contract_abs_bound": ABS_BOUND,
        "counts": counts,
        "worst": worst,
        "inf_cases": total["inf_cases"],
        "elapsed_s": round(elapsed, 2),
        "workers": workers,
        "tools": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
                  "machine": platform.machine()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rek.verify.exhaustive")
    ap.add_argument("--family", choices=UNARY_FAMILIES, action="append")
    ap.add_argument("--domain", choices=("float32_all", "float16_all", "bfloat16_all"), default="float32_all")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=Path("results/verify"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for fam in args.family or UNARY_FAMILIES:
        cert = certify(fam, args.domain, workers=args.workers)
        path = args.out / f"exhaustive_{fam}_{args.domain}.json"
        path.write_text(json.dumps(cert, indent=1, sort_keys=True) + "\n")
        w = cert["worst"]["ulp"]
        print(f"{fam} {args.domain}: n={cert['domain_size']} max_ulp={w['value']:.4g} at {w['bits']} "
              f"in_contract_max_ulp={cert['worst']['ulp_in_contract']['value']:.4g} "
              f"norm_cpu_max={cert['worst']['norm_cpu']['value']:.3g} elapsed={cert['elapsed_s']}s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

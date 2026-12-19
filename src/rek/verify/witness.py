"""Failing proof examples: expression pairs equal in real arithmetic that differ in IEEE float32, decided by exhaustive enumeration with exact witness bit patterns."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from rek.verify.exhaustive import load_emitted, run_emitted
from rek.verify.fp import bits_to_f32, domain_size, domain_values, f32_to_bits
from rek.verify.references import gelu_exact_ref, mp_reference

SCHEMA = "rek.verify.witness/1"


def rms_div32(x: np.ndarray, eps: np.float32) -> np.ndarray:
    d = np.sqrt((x * x + eps).astype(np.float32)).astype(np.float32)
    return (x / d).astype(np.float32)


def rms_rsqrt32(x: np.ndarray, eps: np.float32) -> np.ndarray:
    d = np.sqrt((x * x + eps).astype(np.float32)).astype(np.float32)
    inv = (np.float32(1.0) / d).astype(np.float32)
    return (x * inv).astype(np.float32)


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def decide_rsqrt_pair(eps: float = 1e-5, domain: str = "float32_all", chunk: int = 1 << 24) -> dict:
    e32 = np.float32(eps)
    n = domain_size(domain)
    differ = 0
    first = None
    max_ulp_gap = 0
    max_gap_bits = None
    t0 = time.monotonic()
    with np.errstate(all="ignore"):
        for s in range(0, n, chunk):
            x = domain_values(domain, s, min(n, s + chunk))
            a, b = rms_div32(x, e32), rms_rsqrt32(x, e32)
            bad = ~_same(a, b)
            cnt = int(bad.sum())
            if cnt:
                differ += cnt
                xb = f32_to_bits(x[bad])
                if first is None:
                    first = int(xb[0])
                fin = np.isfinite(a[bad]) & np.isfinite(b[bad])
                gap = np.abs(f32_to_bits(a[bad]).astype(np.int64) - f32_to_bits(b[bad]).astype(np.int64))
                gap = np.where(fin, gap, 0)
                i = int(np.argmax(gap))
                if int(gap[i]) > max_ulp_gap:
                    max_ulp_gap, max_gap_bits = int(gap[i]), int(xb[i])
    out = {
        "pair": {"div": "x / sqrt(mean(x*x) + eps)", "rsqrt": "x * (1 / sqrt(mean(x*x) + eps))"},
        "real_arithmetic": "equal for every real x, since mean(x*x)+eps > 0",
        "float32_model": "width-1 row, every op IEEE binary32 round-to-nearest-even (numpy float32 on this CPU), eps rounded to float32, no FMA",
        "eps": eps,
        "domain": domain,
        "domain_size": n,
        "differing_inputs": differ,
        "fraction": differ / n,
        "max_gap_ulps": max_ulp_gap,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if first is not None:
        out["witness"] = _witness(first, e32)
    unit = first_difference(e32, 0x3F800000, 0x40000000)
    if unit is not None:
        out["witness_in_1_2"] = _witness(unit, e32)
    if max_gap_bits is not None:
        out["max_gap_witness"] = _witness(max_gap_bits, e32)
    return out


def first_difference(e32: np.float32, lo: int, hi: int) -> int | None:
    x = bits_to_f32(np.arange(lo, hi, dtype=np.uint64).astype(np.uint32))
    bad = ~_same(rms_div32(x, e32), rms_rsqrt32(x, e32))
    return int(lo + int(np.argmax(bad))) if bad.any() else None


def _witness(bits: int, e32: np.float32) -> dict:
    x = bits_to_f32(np.array([bits], dtype=np.uint32))
    a, b = rms_div32(x, e32)[0], rms_rsqrt32(x, e32)[0]
    exact = float(np.float64(x[0]) / np.sqrt(np.float64(x[0]) ** 2 + np.float64(e32)))
    return {"x_bits": f"0x{bits:08x}", "x": repr(float(x[0])),
            "div": repr(float(a)), "div_bits": f"0x{int(f32_to_bits(np.array([a]))[0]):08x}",
            "rsqrt": repr(float(b)), "rsqrt_bits": f"0x{int(f32_to_bits(np.array([b]))[0]):08x}",
            "float64_value": repr(exact)}


def gelu_cancellation_witness(bits: int = 0xC122C6F6) -> dict:
    x = bits_to_f32(np.array([bits], dtype=np.uint32))
    mod, digest = load_emitted("gelu_exact")
    emitted = float(run_emitted(mod, x.copy())[0])
    erfc_form = float(np.float32(gelu_exact_ref(x.astype(np.float64))[0]))
    x64 = x.astype(np.float64)
    v1_form = float(np.float32(0.5 * x64[0] * (1.0 + math.erf(x64[0] / math.sqrt(2.0)))))
    return {
        "v1_cancelling_output": repr(v1_form),
        "pair": {"v1_emitted_until_T10b": "0.5*x*(1+erf(x/sqrt2)) in float64, cast to float32", "erfc": "0.5*x*erfc(-x/sqrt2) in float64, cast to float32"},
        "real_arithmetic": "equal for every real x, since 1+erf(z) = erfc(-z)",
        "x_bits": f"0x{bits:08x}", "x": repr(float(x[0])),
        "emitted_output": repr(emitted), "erfc_output": repr(erfc_form),
        "mpmath_120_digits": repr(mp_reference("gelu_exact", float(x[0]), dps=120)),
        "emitted_source_sha256": digest,
    }


def run_all(eps: float = 1e-5) -> dict:
    return {
        "schema": SCHEMA,
        "rsqrt_vs_div": decide_rsqrt_pair(eps),
        "gelu_erf_vs_erfc": gelu_cancellation_witness(),
        "tools": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rek.verify.witness")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--out", type=Path, default=Path("results/verify/witness.json"))
    args = ap.parse_args(argv)
    res = run_all(args.eps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

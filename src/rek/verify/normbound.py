"""Forward error bounds for float32 RMS and layer normalisation as a function of width and row condition, checked against an exact-integer reference on adversarial near-constant rows."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import mpmath
import numpy as np

from rek.contracts import ABS_BOUND, EPS_MIN, TOLERANCES
from rek.verify.exhaustive import load_emitted
from rek.verify.fp import U32, U64

SCHEMA = "rek.verify.normbound/1"


def gamma(j: float, u: float = U32) -> float:
    return j * u / (1.0 - j * u)


def tree_depth(width: int) -> int:
    return max(1, int(math.ceil(math.log2(max(width, 2)))))


def tree_sum32(a: np.ndarray) -> np.ndarray:
    block = 1 << tree_depth(a.shape[1])
    buf = np.zeros((a.shape[0], block), dtype=np.float32)
    buf[:, :a.shape[1]] = a
    while buf.shape[1] > 1:
        half = buf.shape[1] // 2
        buf = (buf[:, :half] + buf[:, half:]).astype(np.float32)
    return buf


def layer_naive32(x: np.ndarray, eps: float) -> np.ndarray:
    n = np.float32(x.shape[1])
    mean = (tree_sum32(x) / n).astype(np.float32)
    c = (x - mean).astype(np.float32)
    var = (tree_sum32((c * c).astype(np.float32)) / n).astype(np.float32)
    d = np.sqrt((var + np.float32(eps)).astype(np.float32)).astype(np.float32)
    return (c / d).astype(np.float32)


def layer_compensated32(x: np.ndarray, eps: float) -> np.ndarray:
    n = np.float32(x.shape[1])
    mean = (tree_sum32(x) / n).astype(np.float32)
    r = (x - mean).astype(np.float32)
    corr = (tree_sum32(r) / n).astype(np.float32)
    c = (r - corr).astype(np.float32)
    var = (tree_sum32((c * c).astype(np.float32)) / n).astype(np.float32)
    d = np.sqrt((var + np.float32(eps)).astype(np.float32)).astype(np.float32)
    return (c / d).astype(np.float32)


def rms32(x: np.ndarray, eps: float) -> np.ndarray:
    n = np.float32(x.shape[1])
    ms = (tree_sum32((x * x).astype(np.float32)) / n).astype(np.float32)
    d = np.sqrt((ms + np.float32(eps)).astype(np.float32)).astype(np.float32)
    return (x / d).astype(np.float32)


def _exact_ints(row: np.ndarray) -> tuple[list[int], int]:
    mant, exp = np.frexp(row.astype(np.float64))
    m = [int(v) for v in np.ldexp(mant, 24).astype(np.int64)]
    e = [int(v) - 24 for v in exp]
    nz = [ei for mi, ei in zip(m, e) if mi != 0]
    emin = min(nz) if nz else 0
    return [mi << (ei - emin) if mi != 0 else 0 for mi, ei in zip(m, e)], emin


def exact_reference(row: np.ndarray, family: str, eps: float) -> tuple[np.ndarray, dict]:
    ints, emin = _exact_ints(row)
    n = len(ints)
    s = sum(ints)
    q = sum(v * v for v in ints)
    with mpmath.workdps(60):
        scale = mpmath.ldexp(1, emin)
        if family == "layer":
            var = mpmath.mpf(n * q - s * s) * scale ** 2 / n ** 2
            denom = mpmath.sqrt(var + mpmath.mpf(eps))
            y = np.array([float(mpmath.mpf(n * v - s) * scale / n / denom) for v in ints])
            mean_abs = mpmath.mpf(sum(abs(v) for v in ints)) * scale / n
            mean_abs_c = mpmath.mpf(sum(abs(n * v - s) for v in ints)) * scale / n / n
            info = {"kappa": float(mean_abs / denom), "kappa_centered": float(mean_abs_c / denom),
                    "var": float(var), "nu": float(var / (var + mpmath.mpf(eps))), "mean": float(mpmath.mpf(s) * scale / n)}
        elif family == "rms":
            ms = mpmath.mpf(q) * scale ** 2 / n
            denom = mpmath.sqrt(ms + mpmath.mpf(eps))
            y = np.array([float(mpmath.mpf(v) * scale / denom) for v in ints])
            info = {"kappa": 1.0, "mean_square": float(ms)}
        else:
            raise ValueError(family)
    return y, info


def _division_bound(elem: np.ndarray, y_abs: np.ndarray, nu: float, r_sq: float, u: float) -> np.ndarray:
    rho = float(np.max(elem))
    upper = (1.0 + rho) * math.sqrt(1.0 + r_sq)
    lower = math.sqrt(max(0.0, math.sqrt(nu) - rho) ** 2 + (1.0 - nu)) * math.sqrt(max(0.0, 1.0 - r_sq))
    if lower <= 0.0:
        return np.full_like(y_abs, np.inf)
    t = max(1.0 / lower - 1.0, 1.0 - 1.0 / upper)
    e = elem / lower + y_abs * t
    return e * (1.0 + u) + u * y_abs


def bound_layer_naive(width: int, kappa: float, nu: float, y_abs: np.ndarray, u: float = U32, depth: int | None = None) -> np.ndarray:
    k = tree_depth(width) if depth is None else depth
    dm = gamma(k + 1, u) * kappa
    elem = dm * (1.0 + u) + u * y_abs
    return _division_bound(elem, y_abs, nu, gamma(k + 8, u), u)


def bound_layer_compensated(width: int, kappa: float, kappa_c: float, nu: float, y_abs: np.ndarray, u: float = U32) -> np.ndarray:
    k = tree_depth(width)
    dm1 = gamma(k + 1, u) * kappa
    dmc = gamma(k + 3, u) * (kappa_c + dm1)
    elem = (dmc + u * (y_abs + dm1)) * (1.0 + u) + u * y_abs
    return _division_bound(elem, y_abs, nu, gamma(k + 8, u), u)


def bound_rms(width: int, y_abs: np.ndarray, u: float = U32, depth: int | None = None) -> np.ndarray:
    k = tree_depth(width) if depth is None else depth
    eps_d = 0.5 * (gamma(k + 2, u) + 2.0 * u) + u
    return y_abs * (u + eps_d) / (1.0 - eps_d) * (1.0 + 4.0 * u) + width * 2.0 ** -149


def bound_cpu_layer(width: int, kappa: float, nu: float, y_abs: np.ndarray, depth: int) -> np.ndarray:
    b64 = bound_layer_naive(width, kappa, nu, y_abs, u=U64, depth=depth)
    return b64 + U32 * (y_abs + b64)


def adversarial_rows(seed: int = 1009) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for width in (2, 3, 16, 17, 128, 1000, 4096):
        for center in (1.0, -1.0, 3.7, 100.0, 4055.0):
            for rel in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                for pattern in ("uniform", "alternating", "outlier"):
                    if pattern == "uniform":
                        p = rng.uniform(-1.0, 1.0, size=width)
                    elif pattern == "alternating":
                        p = np.where(np.arange(width) % 2 == 0, 1.0, -1.0)
                    else:
                        p = np.zeros(width)
                        p[rng.integers(width)] = 1.0
                    x = (center * (1.0 + rel * p)).astype(np.float32)
                    rows.append({"width": width, "center": center, "rel": rel, "pattern": pattern, "x": x})
    return rows


def probe_like_rows(seed: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        sign = (1.0, -1.0, 1.0)[len(out) % 3]
        pert = rng.uniform(-1.0, 1.0, size=16) * 10.0 ** rng.uniform(-4.0, -2.0)
        out.append((sign * (1.0 + pert)).astype(np.float32))
    return out


def _norm(err: np.ndarray, y: np.ndarray, path: str) -> np.ndarray:
    atol, rtol = TOLERANCES[path]
    return err / (atol + rtol * np.abs(y))


def _worst(rec: dict | None, cand: dict, key: str) -> dict:
    return cand if rec is None or cand[key] > rec[key] else rec


def check_layer(rows: list[dict], eps_list: tuple[float, ...], cpu_depth: int) -> dict:
    res = {"rows": 0, "elements": 0, "naive_bound_violations": 0, "comp_bound_violations": 0, "cpu_bound_violations": 0,
           "naive_gpu_fail_rows": 0, "naive_gpu_fail_rows_bound_predicted": 0, "comp_gpu_fail_rows": 0,
           "cpu_tolerance_fail_rows": 0, "max_err_over_bound": {"naive": 0.0, "compensated": 0.0, "cpu": 0.0},
           "worst_naive_norm_gpu": None, "worst_comp_norm_gpu": None, "worst_cpu_norm_cpu": None}
    for eps in eps_list:
        mod, _ = load_emitted("layer", eps)
        for r in rows:
            x = r["x"][None, :]
            y, info = exact_reference(r["x"], "layer", eps)
            ya = np.abs(y)
            naive = layer_naive32(x, eps)[0].astype(np.float64)
            comp = layer_compensated32(x, eps)[0].astype(np.float64)
            with np.errstate(all="ignore"):
                cpu = mod.run(np.ascontiguousarray(x))[0].astype(np.float64)
            en, ec, ep = np.abs(naive - y), np.abs(comp - y), np.abs(cpu - y)
            bn = bound_layer_naive(r["width"], info["kappa"], info["nu"], ya)
            bc = bound_layer_compensated(r["width"], info["kappa"], info["kappa_centered"], info["nu"], ya)
            bp = bound_cpu_layer(r["width"], info["kappa"], info["nu"], ya, cpu_depth)
            res["rows"] += 1
            res["elements"] += int(y.size)
            res["naive_bound_violations"] += int((en > bn).sum())
            res["comp_bound_violations"] += int((ec > bc).sum())
            res["cpu_bound_violations"] += int((ep > bp).sum())
            for name, e, b in (("naive", en, bn), ("compensated", ec, bc), ("cpu", ep, bp)):
                res["max_err_over_bound"][name] = max(res["max_err_over_bound"][name], float(np.max(e / b)))
            nn, nc, npc = _norm(en, y, "gpu"), _norm(ec, y, "gpu"), _norm(ep, y, "cpu")
            nbound = float(np.max(_norm(bn, y, "gpu")))
            if nn.max() > 1.0:
                res["naive_gpu_fail_rows"] += 1
                res["naive_gpu_fail_rows_bound_predicted"] += int(nbound > 1.0)
            res["comp_gpu_fail_rows"] += int(nc.max() > 1.0)
            res["cpu_tolerance_fail_rows"] += int(npc.max() > 1.0)
            meta = {"width": r["width"], "center": r["center"], "rel": r["rel"], "pattern": r["pattern"], "eps": eps,
                    "kappa": info["kappa"]}
            res["worst_naive_norm_gpu"] = _worst(res["worst_naive_norm_gpu"], {**meta, "norm": float(nn.max()), "bound_norm": nbound}, "norm")
            res["worst_comp_norm_gpu"] = _worst(res["worst_comp_norm_gpu"], {**meta, "norm": float(nc.max()),
                                                                            "bound_norm": float(np.max(_norm(bc, y, "gpu")))}, "norm")
            res["worst_cpu_norm_cpu"] = _worst(res["worst_cpu_norm_cpu"], {**meta, "norm": float(npc.max()),
                                                                          "bound_norm": float(np.max(_norm(bp, y, "cpu")))}, "norm")
    return res


def check_rms(rows: list[dict], eps_list: tuple[float, ...]) -> dict:
    res = {"rows": 0, "elements": 0, "bound_violations": 0, "gpu_fail_rows": 0, "max_err_over_bound": 0.0,
           "max_bound_norm_gpu": 0.0, "max_norm_gpu": 0.0}
    for eps in eps_list:
        for r in rows:
            y, _ = exact_reference(r["x"], "rms", eps)
            got = rms32(r["x"][None, :], eps)[0].astype(np.float64)
            e = np.abs(got - y)
            b = bound_rms(r["width"], np.abs(y))
            res["rows"] += 1
            res["elements"] += int(y.size)
            res["bound_violations"] += int((e > b).sum())
            res["max_err_over_bound"] = max(res["max_err_over_bound"], float(np.max(e / b)))
            res["max_norm_gpu"] = max(res["max_norm_gpu"], float(_norm(e, y, "gpu").max()))
            res["max_bound_norm_gpu"] = max(res["max_bound_norm_gpu"], float(_norm(b, y, "gpu").max()))
            res["gpu_fail_rows"] += int(_norm(e, y, "gpu").max() > 1.0)
    return res


def v1_failure_replay(eps: float = 1.13e-7, count: int = 3000, seed: int = 4242) -> dict:
    worst_n, worst_c, fails_n, fails_c, predicted = 0.0, 0.0, 0, 0, 0
    worst_meta = None
    max_bound_comp = 0.0
    for x in probe_like_rows(seed, count):
        y, info = exact_reference(x, "layer", eps)
        nn = _norm(np.abs(layer_naive32(x[None, :], eps)[0] - y), y, "gpu").max()
        nc = _norm(np.abs(layer_compensated32(x[None, :], eps)[0] - y), y, "gpu").max()
        bn = _norm(bound_layer_naive(16, info["kappa"], info["nu"], np.abs(y)), y, "gpu").max()
        bc = _norm(bound_layer_compensated(16, info["kappa"], info["kappa_centered"], info["nu"], np.abs(y)), y, "gpu").max()
        max_bound_comp = max(max_bound_comp, float(bc))
        fails_n += int(nn > 1.0)
        fails_c += int(nc > 1.0)
        predicted += int(nn > 1.0 and bn > 1.0)
        if nn > worst_n:
            worst_n = float(nn)
            worst_meta = {"kappa": info["kappa"], "std": math.sqrt(info["var"]), "bound_norm": float(bn)}
        worst_c = max(worst_c, float(nc))
    return {"eps": eps, "rows": count, "width": 16, "generator": "near_const probe recipe: sign*(1+U(-1,1)*10^U(-4,-2))",
            "naive_fail_rows": fails_n, "naive_fail_rows_bound_predicted": predicted, "naive_worst_norm_gpu": worst_n,
            "naive_worst_row": worst_meta, "compensated_fail_rows": fails_c, "compensated_worst_norm_gpu": worst_c,
            "compensated_max_bound_norm_gpu": max_bound_comp}


def cpu_contract_worst_case(width: int = 4096) -> dict:
    kappa = ABS_BOUND / math.sqrt(EPS_MIN)
    y = np.array([0.0])

    def norm_at(depth: int) -> float:
        return float(_norm(bound_cpu_layer(width, kappa, 0.0, y, depth), y, "cpu")[0])

    lo, hi = 1, width - 1
    if norm_at(lo) > 1.0:
        max_depth = 0
    elif norm_at(hi) <= 1.0:
        max_depth = hi
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if norm_at(mid) <= 1.0 else (lo, mid)
        max_depth = lo
    return {"width": width, "kappa": kappa, "row": "|mean| = ABS_BOUND, var -> 0, eps = EPS_MIN, output y = 0",
            "bound_norm_cpu_sequential_depth": norm_at(width - 1), "bound_norm_cpu_depth_32": norm_at(32),
            "max_depth_certified": max_depth}


def run_all(seed: int = 1009, cpu_depth: int = 4095) -> dict:
    rows = adversarial_rows(seed)
    eps_list = (1e-7, 1.13e-7, 1e-5, 1e-3)
    return {
        "schema": SCHEMA,
        "model": {
            "float32_kernels": "numpy float32 simulation of the Triton bodies: tree reduction over next_power_of_2(width) with zero padding, IEEE round-to-nearest add, mul, div, sqrt; eps rounded to float32",
            "reference": "exact integer sums of the float32 inputs, then mpmath at 60 digits for sqrt and division",
            "u": U32,
            "layer_naive_bound": "D = sqrt(var+eps), kappa = mean|x|/D, nu = var/D^2, k = ceil(log2 width), g(j) = j*u/(1-j*u). Centered error e_i = g(k+1)*kappa*(1+u) + u|y_i| (units of D). Minkowski: d_hat/D in [L, U], U = (1+rho)*sqrt(1+g(k+8)), L = sqrt(max(0, sqrt(nu)-rho)^2 + 1-nu)*sqrt(1-g(k+8)), rho = max e_i. |err_i| <= (e_i/L + |y_i|*max(1/L-1, 1-1/U))*(1+u) + u|y_i|",
            "layer_compensated_bound": "same division step with e_i = (dmc + u(|y_i| + dm1))*(1+u) + u|y_i|, dm1 = g(k+1)*kappa, dmc = g(k+3)*(kappa_c + dm1), kappa_c = mean|x-mean|/D <= 1: kappa enters only through u*g*kappa",
            "rms_bound": "|err_i| <= |y_i|*(u+e_d)/(1-e_d)*(1+4u) + width*2^-149, e_d = (g(k+2)+2u)/2 + u; no row condition",
            "cpu_layer_bound": f"naive bound with u = 2^-53 and summation depth {cpu_depth} (sequential worst case, no pairwise assumption), plus the final float32 cast",
            "assumptions": [
                "IEEE 754 round-to-nearest for every float32 operation, no FMA contraction, no flush-to-zero; Triton may fuse or reorder, which this model does not cover",
                "tl.sum is modelled as a balanced tree of depth ceil(log2 BLOCK); any order with that depth satisfies the same bound",
                "standard model fl(a op b) = (a op b)(1+t), |t| <= u (Higham 2002, ch. 2-4); the derivation is by hand, not machine-checked; the empirical check below counts violations",
            ],
        },
        "layer": check_layer(rows, eps_list, cpu_depth),
        "rms": check_rms(rows, eps_list),
        "v1_failure_replay": v1_failure_replay(),
        "cpu_layer_contract_worst_case": cpu_contract_worst_case(),
        "tools": {"python": sys.version.split()[0], "numpy": np.__version__, "mpmath": mpmath.__version__,
                  "platform": platform.platform()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rek.verify.normbound")
    ap.add_argument("--out", type=Path, default=Path("results/verify/norm_bound.json"))
    args = ap.parse_args(argv)
    res = run_all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("layer", "rms", "v1_failure_replay")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Deterministic public probe bank (SPEC 9.2) and reserved confirmation probes, seeded from a root seed that never depends on target IDs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rek.contracts import ABS_BOUND, MAX_ROWS, MAX_WIDTH, validate_matrix

ROOT_SEED = 0x52454B31
PATTERN7 = np.array([1.25, -0.5, 2.75, -1.75, 0.25, 3.5, -0.875], dtype=np.float64)


@dataclass(frozen=True)
class Probe:
    index: int
    name: str
    purpose: str
    role: str
    x: np.ndarray

    @property
    def elements(self) -> int:
        return int(self.x.size)

    @property
    def shape(self) -> list[int]:
        return [int(self.x.shape[0]), int(self.x.shape[1])]


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([ROOT_SEED, int(seed), int(stream)]))


def _f32(rows) -> np.ndarray:
    x = np.ascontiguousarray(np.asarray(rows, dtype=np.float64).astype(np.float32))
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return validate_matrix(x)


def _scale_rows(base: np.ndarray, lo_exp: float, hi_exp: float, step: float) -> np.ndarray:
    exps = np.arange(lo_exp, hi_exp + 1e-9, step)
    return np.stack([base * (10.0 ** e) for e in exps])


def _bank_arrays(seed: int) -> list[tuple[str, str, np.ndarray]]:
    r = _rng(seed, 1)
    a, b, c = r.normal(size=(3, 7))
    gelu_pts = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    gelu_row = np.concatenate([gelu_pts, -gelu_pts])
    width1 = np.array([[((-1.0) ** k) * 10.0 ** (-8.0 + 0.5 * k)] for k in range(18)])
    near = []
    for sign in (1.0, -1.0, 1.0):
        pert = r.uniform(-1.0, 1.0, size=16) * 10.0 ** r.uniform(-4.0, -2.0)
        near.append(sign * (1.0 + pert))
    extremes = np.array([
        [80.0, -80.0, 0.5, -0.25, 1.0, 0.0, 2.0, -3.0],
        [4000.0, -4000.0, 1.0, -1.0, 0.5, 3.0, -2.0, 0.125],
    ])
    one_hot = np.zeros((4, 9))
    for row, pos in enumerate((0, 3, 5, 8)):
        one_hot[row, pos] = 2.0
    wide_small = r.normal(size=(17, 31)) * (10.0 ** np.arange(-8.0, 0.01, 0.5))[:, None]
    return [
        ("mixed7", "Mixed signs, nonsymmetric, nonzero mean at width 7: centering, ordering, odd symmetry, saturation",
         np.stack([PATTERN7, -0.5 * PATTERN7[::-1] + 0.3, PATTERN7 * 1.7 - 0.9])),
        ("scale_rows", "Rows spanning scales 1e-8 to 1e-1: epsilon location and scale",
         _scale_rows(PATTERN7, -8.0, -1.0, 0.25)),
        ("gelu_points", "Values around +-0.5..+-5: exact versus tanh GELU and sigmoid weighting",
         np.stack([gelu_row, gelu_row[::-1] * 0.75])),
        ("zero_const", "All-zero row plus nonzero constant rows: division protection, centering, softmax normalization",
         np.array([[0.0] * 7, [0.75] * 7, [-3.0] * 7])),
        ("shift", "Repeated row with a constant shift: translation invariance and cancellation",
         np.stack([PATTERN7, PATTERN7 + 1.5, PATTERN7 - 2.25])),
        ("double_width", "Same pattern concatenated with itself at double width: sum versus mean normalization",
         np.stack([np.concatenate([PATTERN7, PATTERN7]), 1e-3 * np.concatenate([PATTERN7, PATTERN7])])),
        ("moved_one_hot", "One nonzero coordinate moved between positions: order dependence and reduction axis", one_hot),
        ("extremes", "One large positive and negative coordinate: stable exponential and reduction", extremes),
        ("row_alone", "Independent row alone: compare with rows_together for cross-row effects", np.stack([a])),
        ("rows_together", "Independent rows together: unexpected cross-row effects", np.stack([a, b, c])),
        ("width1", "Width 1 across magnitudes: degenerate equivalences", width1),
        ("odd33", "Larger odd width 33, normal draws: indexing assumptions", r.normal(size=(2, 33))),
        ("wide129", "Odd width 129 uniform in [-8, 8]: indexing and reductions", r.uniform(-8.0, 8.0, size=(3, 129))),
        ("scale_rows_w31", "Width 31 rows spanning scales 1e-8 to 1: epsilon with a width change", wide_small),
        ("near_const", "Near-constant rows around +-1 with small perturbations: centered cancellation", np.stack(near)),
    ]


def _confirm_arrays(seed: int) -> list[tuple[str, str, np.ndarray]]:
    out = []
    for k in range(4):
        r = _rng(seed, 100 + k)
        if k % 2 == 0:
            scales = 10.0 ** r.uniform(-4.5, -0.5, size=8)
            x = r.normal(size=(8, 33)) * scales[:, None] + 0.2 * scales[:, None]
            out.append((f"confirm_scaled_{k}", "Reserved confirmation: width 33, mixed row scales, nonzero mean", x))
        else:
            x = r.uniform(-8.0, 8.0, size=(4, 127))
            pos = int(r.integers(0, 127))
            x[3, :] = r.normal(size=127) * 0.1
            x[3, pos] = 32.0 if r.random() < 0.5 else -32.0
            out.append((f"confirm_wide_{k}", "Reserved confirmation: width 127 uniform rows plus a sparse outlier row", x))
    return out


def build_bank(seed: int = 0) -> list[Probe]:
    return [Probe(i, n, p, "bank", _f32(x)) for i, (n, p, x) in enumerate(_bank_arrays(seed))]


def build_confirmations(seed: int = 0) -> list[Probe]:
    return [Probe(1000 + i, n, p, "confirm", _f32(x)) for i, (n, p, x) in enumerate(_confirm_arrays(seed))]


def check_probe(p: Probe) -> None:
    rows, width = p.shape
    if not (1 <= rows <= MAX_ROWS and 1 <= width <= MAX_WIDTH):
        raise ValueError(f"probe {p.name} outside shape contract")
    if float(np.max(np.abs(p.x))) > ABS_BOUND:
        raise ValueError(f"probe {p.name} outside value bound")


def describe_bank(seed: int = 0) -> dict:
    def rows(ps):
        return [{"index": p.index, "name": p.name, "role": p.role, "shape": p.shape, "elements": p.elements,
                 "purpose": p.purpose} for p in ps]
    bank, conf = build_bank(seed), build_confirmations(seed)
    return {
        "root_seed": ROOT_SEED,
        "seed": seed,
        "bank": rows(bank),
        "confirmations": rows(conf),
        "total_elements": sum(p.elements for p in bank + conf),
    }


def public_rules(seed: int = 0) -> dict:
    from rek.contracts import ELEMENT_CAP, EPS_MAX, EPS_MIN, FAMILIES, NORM_FAMILIES, QUERY_CAP, SOLVER_SECONDS_CAP, TOLERANCES
    return {
        "schema": "rek.investigator-public/1",
        "families": list(FAMILIES),
        "parameterized_families": list(NORM_FAMILIES),
        "family_definitions": {
            "rms": "x / sqrt(mean(x^2) + e)",
            "layer": "(x - mean(x)) / sqrt(mean((x - mean(x))^2) + e)",
            "l2": "x / sqrt(sum(x^2) + e)",
            "rms_out": "x / (sqrt(mean(x^2)) + e)",
            "softmax": "exp(x - max(x)) / sum(exp(x - max(x)))",
            "silu": "x * sigmoid(x)",
            "gelu_exact": "0.5 * x * (1 + erf(x / sqrt(2)))",
            "gelu_tanh": "0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))",
        },
        "epsilon_bounds": [EPS_MIN, EPS_MAX],
        "tolerances": {k: {"atol": v[0], "rtol": v[1]} for k, v in TOLERANCES.items()},
        "caps": {"queries": QUERY_CAP, "elements": ELEMENT_CAP, "seconds": SOLVER_SECONDS_CAP},
        "acceptance": {"confirmation_slots": 2, "min_widths_above_one": 2, "min_magnitude_decades": 3,
                       "max_relative_epsilon_spread": 0.02,
                       "fit": "inversion median, 65-point log sweep over the epsilon bounds, 32-step golden refinement, endpoints tested, feasible interval by bisection (estimate, not rigorous)"},
        "probe_bank": describe_bank(seed),
    }

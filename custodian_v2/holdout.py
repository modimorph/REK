"""Deterministic adversarial holdout inputs per target (near-constant, large, tiny, zero residual, skewed weights, outliers, swapped order) with float64 expected outputs."""
from __future__ import annotations

import math
import random

import semantics
from wire import ABS_BOUND, to_f32

WIDTHS = (1, 2, 3, 7, 17, 31, 64, 127, 256, 509, 1021, 4093)
CLASSES = ("normal", "micro", "near_constant", "large_magnitude", "tiny", "zero_residual", "skewed_weights", "outliers", "swapped")
ROWS = (1, 2, 3, 5)


def _clip(v):
    return to_f32(max(-ABS_BOUND, min(ABS_BOUND, v)))


def _gauss_row(rng, width, scale, loc=0.0):
    return [_clip(loc + scale * rng.gauss(0.0, 1.0)) for _ in range(width)]


def _make(rng, klass, names, rows, width, shrink):
    x_scale = 1.0
    x = []
    for _ in range(rows):
        if klass == "near_constant":
            c = rng.uniform(-3.0, 3.0)
            x.append(_gauss_row(rng, width, 1e-3 * shrink, c))
        elif klass == "large_magnitude":
            x.append(_gauss_row(rng, width, rng.uniform(100.0, 1000.0) * shrink))
        elif klass == "micro":
            x.append(_gauss_row(rng, width, 10 ** rng.uniform(-6.5, -4.5)))
        elif klass == "tiny":
            x.append(_gauss_row(rng, width, 1e-3))
        elif klass == "outliers":
            row = _gauss_row(rng, width, 1.0)
            for _ in range(max(1, width // 50)):
                j = rng.randrange(width)
                row[j] = _clip(rng.choice((-1.0, 1.0)) * rng.uniform(50.0, 500.0) * shrink)
            x.append(row)
        else:
            x_scale = rng.uniform(0.5, 2.0)
            x.append(_gauss_row(rng, width, x_scale))
    inputs = {"x": x}
    if "r" in names:
        if klass == "zero_residual":
            inputs["r"] = [[0.0] * width for _ in range(rows)]
        elif klass == "micro":
            inputs["r"] = [_gauss_row(rng, width, 10 ** rng.uniform(-6.5, -4.5)) for _ in range(rows)]
        elif klass == "swapped":
            inputs["r"] = [_gauss_row(rng, width, 10.0 * shrink, 3.0) for _ in range(rows)]
        else:
            inputs["r"] = [_gauss_row(rng, width, rng.uniform(0.2, 1.5) * shrink) for _ in range(rows)]
    if "w" in names:
        if klass == "skewed_weights":
            w = [_clip(rng.choice((-1.0, 1.0)) * math.exp(rng.gauss(0.0, 1.5))) for _ in range(width)]
            for j in range(0, width, 7):
                w[j] = 0.0
            inputs["w"] = w
        else:
            inputs["w"] = [_clip(rng.uniform(0.5, 1.5)) for _ in range(width)]
    if "b" in names:
        scale = 5.0 if klass == "skewed_weights" else 0.5
        inputs["b"] = _gauss_row(rng, width, scale)
    if klass == "zero_residual" and "r" not in names:
        inputs["x"][0] = [0.0] * width if rows > 1 else inputs["x"][0]
    return inputs


def _finite(outs):
    for rows in outs.values():
        for row in rows:
            for v in row:
                f = to_f32(v)
                if f != f or f in (math.inf, -math.inf):
                    return False
    return True


def cases(target):
    names = list(target["contract"]["inputs"])
    rng = random.Random(target["holdout_seed"])
    out = []
    for klass in CLASSES:
        for width in WIDTHS:
            rows = rng.choice(ROWS)
            order = list(names)
            if klass == "swapped":
                order = list(reversed(order))
            else:
                rng.shuffle(order)
            sub = random.Random(rng.getrandbits(64))
            for attempt in range(8):
                inputs = _make(sub, klass, names, rows, width, 0.5 ** attempt)
                expected = semantics.evaluate(target["spec"], inputs)
                if _finite(expected):
                    out.append({"case": f"{klass}-{width}", "class": klass, "order": order, "inputs": inputs, "expected": expected})
                    break
    return out

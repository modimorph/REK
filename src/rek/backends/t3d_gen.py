"""Generates the v2-emitted fused residual weighted RMSNorm Triton sources (commit 4a62343 emitter) and checks their IR against a numpy float64 reference; run with PYTHONPATH pointing at the 4a62343 worktree."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from rek.v2 import emit_triton as E
from rek.v2 import ir as IR

VARIANTS = {"w": (1e-5, ("x", "r", "w")), "wb": (3.7e-6, ("x", "r", "w", "b"))}


def build(eps: float, inputs: tuple):
    g = IR.Graph()
    x, r, w = g.input("x"), g.input("r"), g.input("w")
    h = g.binary("add", x, r)
    ms = g.reduce("mean", g.unary("square", h))
    s = g.unary("rsqrt", g.binary("add", ms, g.const(eps)))
    o = g.binary("mul", g.binary("mul", h, s), w)
    if "b" in inputs:
        o = g.binary("add", o, g.input("b"))
    return g, {"out": o, "residual": h}


def numpy_ref(eps, x, r, w, b):
    h = x.astype(np.float64) + r.astype(np.float64)
    o = h / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + eps) * w.astype(np.float64)
    if b is not None:
        o = o + b.astype(np.float64)
    return o, h


def main(out_dir: str) -> None:
    rng = np.random.default_rng(5)
    for name, (eps, inputs) in VARIANTS.items():
        g, roots = build(eps, inputs)
        arrs = {"x": rng.standard_normal((4, 64)), "r": rng.standard_normal((4, 64)), "w": rng.standard_normal(64), "b": rng.standard_normal(64)}
        ev = IR.evaluate(g, roots, arrs)
        o, h = numpy_ref(eps, arrs["x"], arrs["r"], arrs["w"], arrs["b"] if "b" in inputs else None)
        err = max(float(np.abs(ev["out"] - o).max()), float(np.abs(ev["residual"] - h).max()))
        assert err < 1e-12, err
        src = E.render_triton(g, roots, inputs)
        Path(out_dir, f"fused_rms_{name}.py").write_bytes(src)
        print(name, "ir_vs_numpy_max_abs", err, "bytes", len(src))


if __name__ == "__main__":
    main(sys.argv[1])

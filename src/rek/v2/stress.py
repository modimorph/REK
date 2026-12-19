"""Random in-grammar composition stress for the v2 solver: generates seeded IR v2 targets, answers queries in process, and scores recovered, wrong and missed against a holdout-style check."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import numpy as np

from rek.v2 import ir as IR
from rek.v2.emit_cpu import render_cpu
from rek.v2.proto import QueryRejected
from rek.v2.scalar_ref import evaluate_doc
from rek.v2.solve import design, solve_target

MAX_QUERIES, MAX_ELEMENTS = 24, 131072

PASS_ATOL, PASS_RTOL = 2e-5, 2e-4


def random_target(seed: int):
    rng = random.Random(seed)
    for _ in range(200):
        inputs = ["x"] + [n for n in ("r", "w", "b") if rng.random() < 0.3]
        g = IR.Graph()
        mats = [g.input("x")] + ([g.input("r")] if "r" in inputs else [])
        vecs = [g.input(n) for n in ("w", "b") if n in inputs]
        cur = mats[0] if "r" not in inputs or rng.random() < 0.5 else g.binary("add", mats[0], mats[1])
        for _ in range(rng.randint(1, 5)):
            k = rng.random()
            if k < 0.35:
                cur = g.unary(rng.choice(IR.UNARY), cur)
            elif k < 0.55:
                red = g.reduce(rng.choice(IR.REDUCE), g.unary(rng.choice(("square", "abs", "exp")), cur) if rng.random() < 0.5 else cur)
                if rng.random() < 0.4:
                    red = g.binary("add", red, g.const(10.0 ** rng.uniform(-6, -3)))
                cur = g.binary(rng.choice(("sub", "div", "mul")), cur, red)
            elif k < 0.8:
                c = g.const(round(rng.uniform(0.2, 3.0), 3) * rng.choice((1, -1)))
                cur = g.binary(rng.choice(("mul", "add")), cur, c)
            else:
                other = rng.choice(mats + vecs)
                cur = g.binary(rng.choice(("add", "mul", "sub")), cur, other)
        roots = {"out": cur}
        if "r" in inputs and rng.random() < 0.5:
            roots["residual"] = g.binary("add", mats[0], mats[1])
        try:
            IR.validate(g, roots, tuple(inputs), max_depth=IR.MAX_DEPTH)
        except IR.IRError:
            continue
        d = design(seed, 4, 16, tuple(inputs))
        y = IR.evaluate(g, roots, d)["out"]
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e6 or np.ptp(y) < 1e-6 or IR.op_count(g, roots.values()) < 2:
            continue
        return g, roots, tuple(inputs)
    raise RuntimeError("no target")


class InProcessOracle:
    def __init__(self, targets: dict):
        self.targets = targets
        self.used: dict[str, int] = {}
        self.elements: dict[str, int] = {}

    def describe(self, tid):
        g, roots, inputs = self.targets[tid]
        return {"inputs": list(inputs), "outputs": [k for k in IR.OUTPUT_NAMES if k in roots]}

    def query(self, tid, inputs, outputs, request_id=None, order=None):
        n = self.used.get(tid, 0) + 1
        el = self.elements.get(tid, 0) + sum(int(np.asarray(v).size) for v in inputs.values())
        self.used[tid], self.elements[tid] = n, el
        if n > MAX_QUERIES or el > MAX_ELEMENTS:
            raise QueryRejected("budget_exhausted")
        g, roots, names = self.targets[tid]
        if any(not np.all(np.isfinite(inputs[k])) or np.max(np.abs(inputs[k])) > 4096.0 for k in names):
            raise QueryRejected("rejected")
        res = evaluate_doc(IR.to_json(g, roots, names), {k: inputs[k] for k in names})
        out = {k: np.asarray(v, dtype=np.float64).astype(np.float32) for k, v in res.items()}
        if any(not np.all(np.isfinite(v)) for v in out.values()):
            raise QueryRejected("rejected")
        return out


def holdout_pass(target, module_graph) -> bool:
    g, roots, inputs = target
    g2, roots2 = module_graph
    doc = IR.to_json(g, roots, inputs)
    ns: dict = {}
    exec(compile(render_cpu(g2, roots2, inputs), "<candidate>", "exec"), ns)
    rng = np.random.default_rng(99)
    for width in (1, 2, 7, 64, 509, 1500, 4093):
        for scale in (1e-4, 1.0, 20.0, 300.0):
            d = {"x": np.clip(rng.normal(0, 1, (3, width)) * scale, -4096, 4096).astype(np.float32)}
            for n in inputs[1:]:
                d[n] = np.clip(rng.normal(0, 1, (3, width) if n == "r" else (width,)) * (scale if n == "r" else 1.0), -4096, 4096).astype(np.float32)
            ref = evaluate_doc(doc, d)
            got = ns["run"](**d)
            for k in ref:
                e = np.asarray(ref[k], dtype=np.float64).astype(np.float32).astype(np.float64)
                a = got[k].astype(np.float64)
                fin = np.isfinite(e)
                if not np.all(fin):
                    continue
                if not np.all(np.isfinite(a)):
                    return False
                if np.any(np.abs(a - e) > PASS_ATOL + PASS_RTOL * np.abs(e)):
                    return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    targets = {f"rand{a.seed + i}": random_target(a.seed + i) for i in range(a.n)}
    oracle = InProcessOracle(targets)
    rows = []
    for tid, tgt in targets.items():
        t0 = time.monotonic()
        res = solve_target(oracle, tid)
        outcome = "missed"
        if res["status"] == "identified":
            g2, roots2, _ = IR.from_json(res["ir"])
            outcome = "recovered" if holdout_pass(tgt, (g2, roots2)) else "wrong"
        rows.append({"target": tid, "truth": IR.expression_text(tgt[0], tgt[1]), "outcome": outcome, "reason": res.get("reason"), "found": res.get("expression"), "queries": res["queries_used"], "solver_seconds": res.get("solver_seconds"), "seconds": round(time.monotonic() - t0, 2)})
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    summary = {k: sum(1 for r in rows if r["outcome"] == k) for k in ("recovered", "wrong", "missed")} | {"n": len(rows)}
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

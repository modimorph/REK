"""Runs the identifier on every public T8 dev target and scores each recovered variable against the target's known spec."""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import numpy as np

from .emit_numpy import load_numpy_module
from .identify import identify
from .reference import reference_attention
from .targets import all_targets, _spec_target

VARIABLES = ("scale", "causal", "window", "empty_rows", "head_map", "softcap")


def _score_variable(name, spec, truth, classes):
    cls = classes.get(name, [])
    if name == "scale":
        if cls == ["unobservable"]:
            return "class"
        return "exact" if abs(spec.scale - truth.scale) <= 1e-4 * truth.scale else "wrong"
    if name == "softcap":
        if cls == ["unobservable"]:
            return "class"
        if truth.softcap is None:
            return "exact" if spec.softcap is None else "wrong"
        if spec.softcap is None:
            return "class" if _within_bound(cls, truth.softcap) else "wrong"
        return "exact" if abs(spec.softcap - truth.softcap) <= 1e-3 * truth.softcap else "wrong"
    if name == "head_map":
        return "exact" if tuple(spec.head_map) == tuple(truth.head_map) else "wrong"
    if name == "empty_rows":
        if len(cls) > 1:
            return "class" if truth.empty_rows in cls else "wrong"
        return "exact" if spec.empty_rows == truth.empty_rows else "wrong"
    if name == "window" and spec.window is None and truth.window is not None:
        return "class" if _within_bound(cls, truth.window) else "wrong"
    value = getattr(spec, name)
    return "exact" if value == getattr(truth, name) else "wrong"


def _within_bound(cls, value):
    bounds = [c for c in cls if isinstance(c, str) and c.startswith(">=")]
    return bool(bounds) and value >= float(bounds[0][2:])


def _emitted_matches_reference(spec, truth, seed=5):
    rng = np.random.default_rng(seed)
    module = load_numpy_module(spec)
    for lq, lk in ((3, 7), (7, 3), (6, 6)):
        q = rng.standard_normal((truth.heads_q, lq, truth.head_dim)).astype(np.float32)
        k = rng.standard_normal((truth.heads_kv, lk, truth.head_dim)).astype(np.float32)
        v = rng.standard_normal((truth.heads_kv, lk, truth.head_dim)).astype(np.float32)
        ref = reference_attention(truth, q, k, v)
        got = module.run(q, k, v).astype(np.float64)
        if not np.array_equal(np.isnan(ref), np.isnan(got)):
            return False
        if not np.allclose(np.nan_to_num(got), np.nan_to_num(ref), rtol=1e-4, atol=1e-5):
            return False
    return True


def random_family_targets(n, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for idx in range(n):
        heads_kv = int(rng.choice([1, 2, 3, 4]))
        heads_q = heads_kv * int(rng.choice([1, 2, 3, 4]))
        head_dim = int(rng.choice([5, 8, 12, 16, 32]))
        causal = str(rng.choice(["none", "top_left", "bottom_right"]))
        window = None
        if causal != "none" and rng.random() < 0.5:
            window = int(rng.choice([1, 2, 3, 5, 6, 7, 8, 12, 13, 14, 30, 200, 900, 1500, 5000]))
        softcap = None if rng.random() < 0.5 else float(rng.choice([1.0, 3.0, 10.0, 30.0, 50.0, 300.0, 1e5]))
        scale = None if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.02), np.log(3.0))))
        empty = str(rng.choice(["nan", "zero"]))
        finite = bool(rng.random() < 0.2)
        mapping = str(rng.choice(["grouped", "tiled"]))
        out.append(_spec_target(f"rand{idx:03d}", "random family member", heads_q, heads_kv, head_dim,
                                scale=scale, softcap=softcap, causal=causal, window=window, empty=empty,
                                mapping=mapping, finite_mask=finite))
    return out


def run_dev(budget: int = 24, targets=None) -> dict:
    rows = []
    for target in (all_targets() if targets is None else targets):
        result = identify(target.fn, target.heads_q, target.heads_kv, target.head_dim, budget=budget)
        row = {"name": target.name, "positive": target.positive, "why": target.why, "status": result.status,
               "queries": result.queries, "reason": result.reason}
        if target.positive:
            if result.spec is None:
                row["variables"] = {v: "abstained" for v in VARIABLES}
                row["correct"] = False
                row["emitted_matches_reference"] = False
            else:
                row["variables"] = {v: _score_variable(v, result.spec, target.truth, result.classes)
                                    for v in VARIABLES}
                row["correct"] = all(s != "wrong" for s in row["variables"].values())
                row["emitted_matches_reference"] = _emitted_matches_reference(result.spec, target.truth)
            row["unresolved"] = result.classes.get("unresolved", [])
            row["bounded"] = result.classes.get("bounded", [])
        else:
            row["correct"] = result.status == "abstain"
            row["counterexample"] = result.counterexample
        rows.append(row)
    return summarise(rows)


def summarise(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    pos_q = [r["queries"] for r in pos] or [0]
    per_var = {}
    for v in VARIABLES:
        scores = [r["variables"][v] for r in pos]
        per_var[v] = {"exact": scores.count("exact"), "class": scores.count("class"), "n": len(scores)}
    queries = [r["queries"] for r in rows]
    return {
        "positives_correct": sum(r["correct"] for r in pos),
        "positives": len(pos),
        "positives_identified": sum(r["status"] == "identified" for r in pos),
        "positives_equivalence": sum(r["status"] == "equivalence" for r in pos),
        "emitted_matches_reference": sum(r["emitted_matches_reference"] for r in pos),
        "negatives_abstained": sum(r["correct"] for r in neg),
        "negatives": len(neg),
        "per_variable": per_var,
        "queries_median": statistics.median(queries),
        "queries_max": max(queries),
        "queries_median_positive": statistics.median(pos_q),
        "queries_max_positive": max(pos_q),
        "rows": rows,
    }


def markdown(summary) -> str:
    lines = ["| Target | Kind | Status | Queries | Result |", "|---|---|---|---|---|"]
    for r in summary["rows"]:
        if r["positive"]:
            detail = "all variables right" if r["correct"] else "WRONG: " + ", ".join(
                k for k, s in r["variables"].items() if s in ("wrong", "abstained"))
            if r.get("unresolved"):
                detail += f"; class on {', '.join(r['unresolved'])}"
            if r.get("bounded"):
                detail += f"; bound on {', '.join(r['bounded'])}"
        else:
            detail = r["reason"]
        lines.append(f"| {r['name']} | {'pos' if r['positive'] else 'neg'} | {r['status']} | {r['queries']} | {detail} |")
    lines.append("")
    lines.append("| Variable | Exact | Correct class | Denominator |")
    lines.append("|---|---|---|---|")
    for v, c in summary["per_variable"].items():
        lines.append(f"| {v} | {c['exact']} | {c['class']} | {c['n']} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rek.attn.dev")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--json", dest="json_path")
    parser.add_argument("--sweep", type=int, default=0, help="score N random family members instead of the dev set")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)
    targets = random_family_targets(args.sweep, args.seed) if args.sweep else None
    summary = run_dev(args.budget, targets)
    if args.json_path:
        with open(args.json_path, "w") as fh:
            json.dump(summary, fh, indent=1, default=str)
    print(markdown(summary))
    print()
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, default=str))
    ok = summary["positives_correct"] == summary["positives"] and summary["negatives_abstained"] == summary["negatives"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

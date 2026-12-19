"""Summarises T3e raw results (prefill coverage proof, cold and warm device time, percent of speed of light) into a sanitised JSON and a markdown table."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

METHODS = ("cand_nan", "cand_empty", "compiled", "frms", "eager")


def load(root, variant, sessions):
    return [json.loads((Path(root) / f"t3e-{variant}-{s}" / "out" / "result.json").read_text()) for s in sessions]


def summarise(results):
    shapes = []
    for i, rec in enumerate(results[0]["shapes"]):
        row = {"shape": rec["shape"], "sol_us": rec["sol_us"], "k_cold": rec["k_cold"], "cold_footprint_mb": rec["cold_footprint_mb"], "warm_footprint_mb": rec["warm_footprint_mb"], "methods": {}}
        for m in METHODS:
            row["methods"][m] = {}
            for kind in ("cold", "warm"):
                meds = [r["shapes"][i]["methods"][m][kind]["median_us"] for r in results]
                med = statistics.median(meds)
                row["methods"][m][kind] = {"session_medians_us": meds, "median_us": med, "pct_sol": rec["sol_us"] / med * 100.0}
        shapes.append(row)
    return shapes


def main(root, out_path):
    out = {}
    for variant, sessions in (("w", (2, 3)), ("wb", (1, 2))):
        res = load(root, variant, sessions)
        out[variant] = {
            "sessions": list(sessions),
            "coverage": [[{"shape": c["shape"], "pass": c["pass"]} for c in r["coverage"]] for r in res],
            "coverage_all_pass": all(r["coverage_all_pass"] for r in res),
            "gpu_before": [{k: r["gpu_state_before"][k] for k in ("clocks.sm", "temperature.gpu", "utilization.gpu", "clocks_throttle_reasons.active")} for r in res],
            "shapes": summarise(res),
        }
    Path(out_path).write_text(json.dumps(out, indent=1, sort_keys=True))
    for variant, v in out.items():
        print("variant", variant, "coverage_all_pass", v["coverage_all_pass"], "shapes covered", len(v["coverage"][0]))
        print("| Shape | SoL us | Method | Cold us | Cold %SOL | Warm us | Warm %SOL |")
        for s in v["shapes"]:
            for m in METHODS:
                c, w = s["methods"][m]["cold"], s["methods"][m]["warm"]
                print(f"| {s['shape']} | {s['sol_us']:.2f} | {m} | {c['median_us']:.2f} | {c['pct_sol']:.0f} | {w['median_us']:.2f} | {w['pct_sol']:.0f} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

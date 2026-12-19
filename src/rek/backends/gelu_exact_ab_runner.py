"""Device-side T10c runner: runs the families-mode correctness and interleaved timing of kernel_gap_runner, plus a tail-witness, infinity and signed-zero check of every gelu_exact bundle against precomputed mpmath values."""
from __future__ import annotations

import json
import math
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_runner as g  # noqa: E402
import kernel_gap_runner as k  # noqa: E402


def witness_check(torch, mods, job):
    out = {}
    bits = np.array(job["witness_bits"], dtype=np.uint32)
    x = torch.from_numpy(bits.view(np.float32).reshape(1, -1).copy()).to("cuda")
    truth = job["witness_truth"]
    for name, mod in mods.items():
        y = mod.run(x).cpu().numpy().reshape(-1)
        rec = []
        for b, t, v in zip(job["witness_bits"], truth, y):
            if t is None:
                continue
            rel = abs(float(v) - t) / abs(t) if t != 0.0 else abs(float(v))
            rec.append({"bits": hex(b), "got": repr(float(v)), "true": repr(t), "rel_err": rel})
        special = torch.tensor([[-math.inf, math.inf, 0.0, -0.0]], dtype=torch.float32, device="cuda")
        s = mod.run(special).cpu().numpy().reshape(-1)
        out[name] = {
            "tails": rec,
            "max_rel_err": max(r["rel_err"] for r in rec),
            "minus_inf_is_neg_zero": bool(s[0] == 0.0 and math.copysign(1.0, float(s[0])) == -1.0),
            "plus_inf_is_inf": bool(s[1] == math.inf),
            "zero_is_zero": bool(s[2] == 0.0),
            "neg_zero_is_zero": bool(s[3] == 0.0),
        }
    return out


def main(argv):
    job_dir = argv[2]
    job = json.load(open(os.path.join(job_dir, "job.json")))
    os.makedirs(os.path.join(job_dir, "out"), exist_ok=True)
    try:
        import torch
        import triton
        torch.cuda.set_device(0)
        result = k.mode_families(torch, triton, job_dir, job)
        rels = job["families"]["gelu_exact"]
        mods = {n: g.load_module(os.path.join(job_dir, "bundles", rel), 0) for n, rel in rels.items()}
        result["witness"] = witness_check(torch, mods, job)
        result["status"] = "ok"
    except Exception as exc:
        result = {"status": "error", "error": g.short_error(exc), "trace": traceback.format_exc()[-3000:]}
    json.dump(result, open(os.path.join(job_dir, "out", "result.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

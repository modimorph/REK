"""CUDA matrix of the v2 emitted Triton kernels (560 checks) against the dev oracle reference; run from the repo root on a CUDA host: python tests/v2/device_matrix.py OUT.json"""
import json, sys, importlib.util, tempfile, pathlib
import numpy as np, torch
sys.path.insert(0, "tests/v2")
from test_emit_triton2 import CASES, source
from rek.v2.dev_oracle import contract_of, reference
from rek.v2.solve import design
from rek.contracts import compare
SHAPES = [(1,1),(1,2),(3,7),(9,7),(5,13),(4,129),(2,127),(3,251),(2,997),(4,1021),(2,4093),(2,4096),(64,129),(64,4093)]
tmp = pathlib.Path(tempfile.mkdtemp())
res = []
for tid in sorted(CASES):
    names, _ = contract_of(tid)
    p = tmp / f"k_{tid.replace('-','_')}.py"; p.write_bytes(source(tid))
    spec = importlib.util.spec_from_file_location(p.stem, p); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    kinds = ["base", "near_constant", "exact_constant", "all_zero"]
    if "w" in names: kinds.append("nonuniform_w")
    if "r" in names: kinds.append("zero_residual")
    for kind in kinds:
        for i, (rows, width) in enumerate(SHAPES):
            d = design(500 + i, rows, width, tuple(names))
            rng = np.random.default_rng(900 + i)
            if kind == "near_constant": d["x"] = (3.0 + 1e-5 * rng.normal(0, 1, (rows, width))).astype(np.float32)
            elif kind == "exact_constant": d["x"] = np.full((rows, width), 3.0, np.float32)
            elif kind == "all_zero":
                d["x"] = np.zeros((rows, width), np.float32)
                if "r" in d: d["r"] = np.zeros((rows, width), np.float32)
            elif kind == "nonuniform_w": d["w"] = (rng.uniform(-3, 3, width) * (rng.random(width) > 0.1)).astype(np.float32)
            elif kind == "zero_residual": d["r"] = np.zeros((rows, width), np.float32)
            d = {k: d[k] for k in names}
            out = mod.run(**{k: torch.from_numpy(v).cuda() for k, v in d.items()})
            torch.cuda.synchronize()
            want = reference(tid, d)
            outs = {}
            for k in want:
                c = compare(want[k], out[k].cpu().numpy(), "gpu")
                outs[k] = {"pass": bool(c["pass"]), "max_abs": float(c["max_abs_error"]), "max_norm": float(c["max_norm_error"])}
            res.append({"tid": tid, "kind": kind, "rows": rows, "width": width, "outs": outs, "pass": all(o["pass"] for o in outs.values())})
info = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
json.dump({"info": info, "results": res, "n_fail": sum(not r["pass"] for r in res)}, open(sys.argv[1], "w"))
print("MATRIX", len(res), "fail", sum(not r["pass"] for r in res), "max_abs", max(o["max_abs"] for r in res for o in r["outs"].values()), "max_norm", max(o["max_norm"] for r in res for o in r["outs"].values()))

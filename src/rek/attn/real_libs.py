"""Runs the T8 attention identifier against real PyTorch scaled_dot_product_attention configs on a CUDA device and scores each identified spec against documented semantics."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from .identify import identify
from .spec import default_scale, grouped_map

VARIABLES = ("scale", "causal", "window", "empty_rows", "head_map", "softcap")


def _config(name, backend, dtype, causal, mask, scale, heads_q, heads_kv, gqa_flag, head_dim=16):
    return {"name": name, "backend": backend, "dtype": dtype, "causal": causal, "mask": mask, "scale": scale,
            "heads_q": heads_q, "heads_kv": heads_kv, "gqa_flag": gqa_flag, "head_dim": head_dim}


def configs():
    c = []
    for backend in ("math", "efficient", "auto"):
        c.append(_config(f"plain_{backend}_f32", backend, "float32", False, None, None, 4, 4, False))
        c.append(_config(f"is_causal_{backend}_f32", backend, "float32", True, None, None, 4, 4, False))
    c.append(_config("is_causal_cudnn_f32", "cudnn", "float32", True, None, None, 4, 4, False))
    c.append(_config("boolmask_bottom_right_math_f32", "math", "float32", False, "bottom_right", None, 4, 4, False))
    c.append(_config("boolmask_bottom_right_efficient_f32", "efficient", "float32", False, "bottom_right", None, 4, 4, False))
    c.append(_config("boolmask_top_left_math_f32", "math", "float32", False, "top_left", None, 4, 4, False))
    c.append(_config("boolmask_top_left_efficient_f32", "efficient", "float32", False, "top_left", None, 4, 4, False))
    c.append(_config("scale0p3_is_causal_math_f32", "math", "float32", True, None, 0.3, 4, 4, False))
    c.append(_config("scale0p3_is_causal_efficient_f32", "efficient", "float32", True, None, 0.3, 4, 4, False))
    c.append(_config("scale0p3_plain_auto_f32", "auto", "float32", False, None, 0.3, 4, 4, False))
    for backend in ("math", "efficient", "auto"):
        c.append(_config(f"gqa8x2_is_causal_{backend}_f32", backend, "float32", True, None, None, 8, 2, True))
    c.append(_config("gqa8x2_plain_math_f32", "math", "float32", False, None, None, 8, 2, True))
    c.append(_config("gqa8x1_boolmask_bottom_right_math_f32", "math", "float32", False, "bottom_right", None, 8, 1, True))
    for backend in ("flash", "efficient", "math", "auto"):
        c.append(_config(f"is_causal_{backend}_f16", backend, "float16", True, None, None, 4, 4, False))
    c.append(_config("plain_flash_f16", "flash", "float16", False, None, None, 4, 4, False))
    c.append(_config("is_causal_flash_bf16", "flash", "bfloat16", True, None, None, 4, 4, False))
    c.append(_config("is_causal_math_bf16", "math", "bfloat16", True, None, None, 4, 4, False))
    return c


def expected_spec(cfg):
    return {
        "scale": cfg["scale"] if cfg["scale"] is not None else default_scale(cfg["head_dim"]),
        "causal": {"is_causal": "top_left", "bottom_right": "bottom_right", "top_left": "top_left"}.get(
            "is_causal" if cfg["causal"] else cfg["mask"], "none"),
        "window": None,
        "head_map": tuple(grouped_map(cfg["heads_q"], cfg["heads_kv"])),
        "softcap": None,
    }


def make_target(cfg):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F

    dtype = getattr(torch, cfg["dtype"])
    backends = {"math": [SDPBackend.MATH], "efficient": [SDPBackend.EFFICIENT_ATTENTION],
                "flash": [SDPBackend.FLASH_ATTENTION], "cudnn": [SDPBackend.CUDNN_ATTENTION], "auto": None}[cfg["backend"]]

    def run(q, k, v):
        tq, tk, tv = (torch.from_numpy(np.ascontiguousarray(x)).cuda().to(dtype).unsqueeze(0) for x in (q, k, v))
        lq, lk = tq.shape[2], tk.shape[2]
        kwargs = {}
        if cfg["causal"]:
            kwargs["is_causal"] = True
        if cfg["mask"] is not None:
            shift = lk - lq if cfg["mask"] == "bottom_right" else 0
            kwargs["attn_mask"] = torch.ones(lq, lk, dtype=torch.bool, device="cuda").tril(diagonal=shift)
        if cfg["scale"] is not None:
            kwargs["scale"] = cfg["scale"]
        if cfg["gqa_flag"]:
            kwargs["enable_gqa"] = True
        if backends is None:
            out = F.scaled_dot_product_attention(tq, tk, tv, **kwargs)
        else:
            with sdpa_kernel(backends):
                out = F.scaled_dot_product_attention(tq, tk, tv, **kwargs)
        torch.cuda.synchronize()
        return out.squeeze(0).float().cpu().numpy()

    return run


def _score(name, spec, expected, classes):
    cls = classes.get(name, [])
    if name == "empty_rows":
        return "observed:" + (",".join(cls) if len(cls) > 1 else spec.empty_rows)
    if name == "scale":
        if cls == ["unobservable"]:
            return "class"
        return "agree" if abs(spec.scale - expected["scale"]) <= 1e-4 * expected["scale"] else "disagree"
    if name == "softcap":
        if cls == ["unobservable"] or spec.softcap is None:
            return "agree"
        return "disagree"
    if name == "head_map":
        return "agree" if tuple(spec.head_map) == expected["head_map"] else "disagree"
    if name == "window":
        return "agree" if spec.window is None else "disagree"
    return "agree" if getattr(spec, name) == expected[name] else "disagree"


def run_config(cfg):
    started = time.perf_counter()
    try:
        target = make_target(cfg)
        rng = np.random.default_rng(3)
        target(*(rng.standard_normal((h, 4, cfg["head_dim"])).astype(np.float32) for h in (cfg["heads_q"], cfg["heads_kv"], cfg["heads_kv"])))
    except Exception as exc:
        return {"name": cfg["name"], "outcome": "backend_unavailable", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    result = identify(target, cfg["heads_q"], cfg["heads_kv"], cfg["head_dim"])
    row = {"name": cfg["name"], "status": result.status, "queries": result.queries, "reason": result.reason,
           "counterexample": result.counterexample, "seconds": round(time.perf_counter() - started, 2)}
    if result.spec is None:
        row["outcome"] = "abstain"
        return row
    expected = expected_spec(cfg)
    row["variables"] = {v: _score(v, result.spec, expected, result.classes) for v in VARIABLES}
    row["outcome"] = "agree" if all(s in ("agree", "class") or s.startswith("observed:") for s in row["variables"].values()) else "disagree"
    row["identified"] = result.spec.to_dict()
    row["unresolved"] = result.classes.get("unresolved", [])
    row["bounded"] = result.classes.get("bounded", [])
    return row


def main(out_path):
    import torch
    import triton

    info = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": sys.version.split()[0],
            "numpy": np.__version__, "torch": torch.__version__, "triton": triton.__version__,
            "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    try:
        import flash_attn
        info["flash_attn"] = flash_attn.__version__
    except ImportError:
        info["flash_attn"] = None
    rows = [run_config(cfg) for cfg in configs()]
    with open(out_path, "w") as fh:
        json.dump({"info": info, "rows": rows}, fh, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])

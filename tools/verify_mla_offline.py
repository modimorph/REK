"""CPU-only checks of sm_89 compilation or numerical interpretation.

Run each mode in a fresh process, with PYTHONPATH=src. No GPU is required.
"""

import os
import argparse
import json
import hashlib


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mode", choices=["compile", "interpret"])
mode = p.parse_args().mode
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TRITON_INTERPRET"] = "1" if mode == "interpret" else "0"

import triton
import triton.language as tl
import rek.mla_device as m

fn = m._get_triton_kernel(triton, tl)
if mode == "compile":
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    types = ["*fp32"] * 7 + ["i32"] * 17 + ["fp32"] + ["constexpr"] * 4
    assert len(types) == len(fn.arg_names)
    r = []
    for b in [(16, 8, 8, 8), (16, 64, 8, 16), (16, 32, 16, 16)]:
        a = ASTSource(
            fn,
            signature=dict(zip(fn.arg_names, types)),
            constexprs=dict(zip(fn.arg_names[-4:], b)),
        )
        k = triton.compile(
            a, target=GPUTarget("cuda", 89, 32), options={"num_warps": 4}
        )
        cubin = k.asm["cubin"]
        assert cubin[:4] == b"\x7fELF"
        r.append(
            dict(blocks=b, bytes=len(cubin), sha256=hashlib.sha256(cubin).hexdigest())
        )
    print(json.dumps(dict(triton=triton.__version__, compiled=r)))
else:
    import torch

    res = []
    # Exercise sequence tails and non-power-of-two dimensions across the 16-key block.
    tails = tuple(
        (
            f"tail_{n}",
            m.mp.Dims(
                tokens=n, model=24, heads=3, latent=19, content=11, shared=9, value=13
            ),
        )
        for n in (1, 15, 16, 17, 33)
    )
    for idx, (label, d) in enumerate(m.DEFAULT_SHAPES + tails):
        for mode in m.MODES:
            f = m.make_preprojected_fixture(
                d, 7 + 100 * idx + (17 if mode == "decode" else 0), mode
            )
            t = f["tensors"]
            q, s, c, k, w, g, wo = [
                torch.from_numpy(t[x])
                for x in ("q_lat", "qs", "c", "ks", "wuv", "gate_logits", "wo")
            ]
            h, n, l = q.shape
            o = torch.full((n, h, d.value), float("nan"), dtype=torch.float32)
            fn[(n, h)](
                q,
                s,
                c,
                k,
                w,
                g,
                o,
                *q.stride()[:2],
                *s.stride()[:2],
                c.stride(0),
                k.stride(0),
                *w.stride()[:2],
                *g.stride()[:2],
                *o.stride()[:2],
                d.tokens,
                l,
                d.shared,
                d.value,
                f["row_offset"],
                float(f["scale"]),
                BLOCK_K=16,
                BLOCK_L=max(8, triton.next_power_of_2(l)),
                BLOCK_S=max(8, triton.next_power_of_2(d.shared)),
                BLOCK_V=max(8, triton.next_power_of_2(d.value)),
                num_warps=4,
            )
            out = (o.reshape(n, -1) @ wo).numpy()
            res.append(
                {
                    "shape": label,
                    "mode": mode,
                    "fixture": f["fixture_digest"],
                    "comparison": m.compare(f["ref_out"], out, "cpu"),
                }
            )
    print(json.dumps(res))
    if not all(x["comparison"]["pass"] for x in res):
        raise SystemExit(1)

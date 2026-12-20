"""Run the fixed prefill screen from the repository root on a reserved CUDA GPU.

PYTHONPATH=src python -m tools.screen_mla_tiles
A zero query tile identifies the original one-query implementation.
"""

import json


def main():
    import torch
    import triton
    import triton.language as tl

    from rek import mla_device as md
    from rek import mla_profile as mp
    from tools import mla_roofline as mr
    from tools import mla_tiled as mt

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")

    def run(n, seed, choices):
        dims = mr.resolve_dims(mr.DEFAULT_SHAPE, tokens=n)
        fx = mp.make_profile_fixture(dims, seed, "prefill")
        gt = {
            name: torch.from_numpy(v).to(dev).contiguous()
            for name, v in fx["tensors"].items()
        }
        out = torch.full((n, dims.heads, dims.value), float("nan"), device=dev)
        stats = []
        for tile, kt, warps in choices:
            if not tile:
                launch, _ = mr._make_kernel_launcher(
                    triton, tl, gt, out, dims, 0, n, fx["scale"], num_warps=warps
                )
            else:
                launch = mt.make_launcher(gt, out, fx["scale"], tile, kt, warps)
            out.fill_(float("nan"))
            launch()

            def valid():
                return [
                    md.compare(
                        fx["ref_gated"], out.flatten(1).cpu().numpy(), path="gpu"
                    ),
                    md.compare(
                        fx["ref_out"],
                        (out.flatten(1) @ gt["wo"]).cpu().numpy(),
                        path="gpu",
                    ),
                ]

            tests = valid()
            if not all(x["pass"] for x in tests):
                raise RuntimeError(f"Wrong answer before timing: {tests}")
            t = mr._time_cuda_graph(
                torch,
                dev,
                launch,
                out,
                fx["ref_gated"],
                n,
                dims.channels,
                warmup=8,
                graph_launches=50,
                blocks=30,
                replays_per_block=4,
            )
            if (
                not all(x["pass"] for x in valid())
                or not t["graph_replay_verified"]
                or t["timer_limited"]
            ):
                raise RuntimeError(f"Invalid graph timing: {t}")
            stats.append(
                {
                    "config": [tile, kt, warps],
                    "timing": t["timing_us"],
                    "verified": tests,
                }
            )
        return stats

    choices = [(0, 16, 1)] + [
        (q, b, w) for q in (16, 32) for b in (16, 32) for w in (1, 2, 4)
    ]
    a = run(256, 7, choices)
    best = min(a[1:], key=lambda x: x["timing"]["median_us"])["config"]
    print(
        json.dumps(
            {
                "dev": a,
                "best": best,
                "holdout": {
                    str(n): run(n, 99137, [best, (0, 16, 1)]) for n in [257, 384, 512]
                },
            }
        )
    )


if __name__ == "__main__":
    main()

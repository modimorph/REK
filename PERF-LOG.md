# REK performance log

One row per performance experiment, failures included. Protocol: SPEC 13.2 (30 paired blocks, 15 AB / 15 BA fixed shuffle, CUDA events around repeated blocks, >= 20 warmups, reps calibrated to >= 5 ms for the faster method, 2,000-sample seeded bootstrap of the median ratio). Ratio = baseline us / candidate us (above 1 means the candidate is faster). Speed of light (SoL) = logical bytes (read + write, float32) / 1008 GB/s; FLOPs are negligible for these kernels.

| Date-time (UTC) | Code hash | Change | Command | GPU state | Shape | Baseline median us (p10/p90) | Candidate median us (p10/p90) | Median ratio [95% CI] | % of SoL (candidate) | Quality vs reference | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-15 21:04 | kernel src 89956af1181d, runner 31ecf10ca920 | First rms Triton kernel (eps 1.3e-5, one program per row, NaN-prefilled output) vs `torch_eager_rms_composite`; job bench-rms-1 | `bench_on_gpu("bench-rms-1", "rms_dev", render_triton(make_ir("rms", 1.3e-5)), ir)` | WSL2; before: 35 C, 1500/810 MHz SM/mem (idle), 21.8 W, util 1 %, no throttle; after: 37 C, 2595/10251 MHz, 60.9 W, util 0 %, no throttle; no contamination flag; ~9.8 GB VRAM held by another idle service | [1,1024] | 36.43 (35.70/37.07) | 22.44 (22.11/23.04) | 1.616 [1.608, 1.630] | 0.04 % (SoL 0.008 us) | max norm err 5.7e-4 of gpu tol, before and after; kernel proof yes | faster_in_session |
| 2026-12-15 21:04 | same | same | same | same | [16,4096] | 38.60 (35.53/44.38) | 22.42 (22.01/22.76) | 1.704 [1.654, 1.821] | 2.3 % (SoL 0.52 us) | max norm err 9.9e-4 of gpu tol | faster_in_session |
| 2026-12-15 21:04 | same | same | same | same | [64,4096] | 36.86 (35.60/41.70) | 22.26 (21.95/22.62) | 1.667 [1.627, 1.705] | 9.4 % (SoL 2.08 us) | max norm err 8.6e-4 of gpu tol | faster_in_session |

Notes for the 2026-12-15 rows:
- Bound type: overhead (host launch path). Candidate time is flat at ~22 us from 8 KB to 2 MiB per call, so both methods measure the Python dispatch and launch path, not device memory bandwidth. The candidate pays one extra fill kernel for the NaN prefill.
- Cold first call (fresh Triton cache per job): 0.698 s for [1,1024] (BLOCK 1024 compile). [16,4096] 0.128 s was a new BLOCK 4096 compile. [64,4096] 0.001 s reused BLOCK 4096 (warm cache, not a cold compile).
- One session, one machine. The interval covers this session only.

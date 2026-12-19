# REK v2 timing (track T3)

Date: 2026-12-16. Card: RTX 4090 under WSL2, torch 2.14.1+cu132, triton 3.8.0, driver 617.42. Target: `gelu_tanh` (the v1 timed target). Shapes `[1,1024]`, `[16,4096]`, `[64,4096]`. Raw samples: `runs/t3/` (git-ignored). Sanitised numbers: `results/timing_v2_summary.json`. One row per experiment: `PERF-LOG.md`.

## 1. Contamination cause (v1: 12 % util just before the window)

Cause: the bench process's own CUDA context creation. It is not the tail of the REK validation job.

Evidence (NVML utilisation at 20.0 Hz, job `t3-contam-1`, 20 bench starts, shuffled, 5 per condition):

| Condition before bench start | v1 flag (util > 10 %) | Nonzero reads | NVML trace from validate end to bench spawn |
|---|---|---|---|
| idle, no validate job | 1 / 5 | 2 / 5 | 0 % in every sample (5 s before spawn) |
| validate end, gap 0 s | 0 / 5 | 2 / 5 | no window |
| validate end, gap 3 s | 0 / 5 | 3 / 5 | 0 % in every sample |
| validate end, gap 15 s | 1 / 5 | 2 / 5 | 0 % in every sample |

- Flag rate does not depend on the gap. The idle control flags as often as the gap runs (2 of 20 overall, 10 %).
- Every read lands 0.86-1.00 s after spawn, inside a burst of 4-14 % that lasts about 0.3 s. That burst is in the bench process's own startup.
- Stage-resolved probe (`t3-ctxprobe-1`, 12 runs of a bare torch process): util is 0 % through `import torch` and `import triton` in 12 of 12 runs. A burst of 9-16 % (median peak 14 %, median length 0.30 s) follows in 12 of 12 runs, onset median 0.06 s after `torch.cuda.set_device(0)` returns (spread 0.06 s). Context creation and the first kernel are 0.03 s apart, so the two are not separated.
- Guard sample before any timing (`t3-guard-1`): 60 s, 1221 samples at 20.0 Hz, util 0 % in all, VRAM constant. An idle foreign llama server holds about 9.4 GB; it was not touched.
- Remaining unknown: why NVML reports the burst after, not during, context creation. The lag is consistent with the NVML sample window, but I did not test that.

Fix used (procedure, not threshold): read the v1 10 % utilisation rule 5 s after context creation, never in its first second. All 3 sessions read 0 %, and the NVML trace from 1 s after context creation to the read was 0 % in every sample.

### 1b. Disclosure: this is a procedure change, not a threshold change

- v1 rule (unchanged): the bench process reads `nvidia-smi` utilisation before the timed window; above 10 % raises the contamination flag and the verdict becomes `inconclusive`.
- v2 procedure change: that read now happens 5 s after CUDA context creation (`--settle-s 5`), not about 1 s after it. The 10 % threshold is the same.
- Why: in 20 bench starts the old read flagged 2 of 20 (10 %), idle control included, and every read sat inside the 0.3 s util burst of the bench process's own context creation. The flag measured our own startup, not foreign load.
- Cost of the change: the new read cannot see load that ends within the first seconds after context creation. A foreign job that is still running at 5 s is still caught. The 60 s guard sample (`t3-guard-1`) and the NVML trace add independent evidence of an idle card.
- Old procedure, same sessions: the runner also records the read at the old position (`gpu_state_before_literal_v1_position`). It was 0 % in all 3 sessions, so the old procedure would have raised no flag and every verdict in section 2 stands unchanged under both procedures.
- Old procedure, v1 run: `results/SUMMARY.md` keeps its verdict `inconclusive [contamination]` (12 % read, 3 shapes, ratio about 2.8). It is not rewritten. The v2 flag rate on the old read is 2 of 20 starts; on the new read it was 0 in the 3 timed sessions (the 20-start experiment itself did not repeat the new read).

## 2. Paired results, 3 independent sessions (separate processes and ssh jobs)

Order seeds 1305, 1306, 1307. v1 rules unchanged: 30 pairs, 15 AB / 15 BA, 2,000-sample bootstrap, threshold 1.05. `*` = timer-limited flag. Ratio = baseline / candidate; above 1 means the Triton kernel is faster.

| Shape | View | Baseline | Ratio base/cand, 3 session medians | Worst CI lower / upper | Verdicts (s1,s2,s3) | Cand median us (graph or launch) | Base median us |
|---|---|---|---|---|---|---|---|
| [1, 1024] | launch-inclusive | eager | 2.907, 2.793, 2.796 | 2.769 / 3.032 | faster,faster,faster | 23.33 | 65.68 |
| [1, 1024] | launch-inclusive | compiled | 1.127, 1.152, 1.227 | 0.931 / 1.256 | inconclusive,faster,faster | 26.52 | 32.21 |
| [1, 1024] | device-only (CUDA graph) | eager | 4.228, 4.263, 4.202 | 4.143 / 4.312 | faster,faster,faster | 2.15 | 8.97 |
| [1, 1024] | device-only (CUDA graph) | compiled | 0.465, 0.465, 0.470 | 0.460 / 0.473 | slower*,slower*,slower* | 2.07 | 0.97 |
| [16, 4096] | launch-inclusive | eager | 2.997, 3.024, 3.102 | 2.956 / 3.120 | faster,faster,faster | 27.18 | 82.55 |
| [16, 4096] | launch-inclusive | compiled | 1.120, 1.110, 1.158 | 1.085 / 1.181 | faster,faster,faster | 26.78 | 30.54 |
| [16, 4096] | device-only (CUDA graph) | eager | 3.441, 3.455, 3.382 | 3.357 / 3.485 | faster,faster,faster | 2.86 | 9.75 |
| [16, 4096] | device-only (CUDA graph) | compiled | 0.451, 0.448, 0.450 | 0.445 / 0.454 | slower,slower*,slower | 2.79 | 1.26 |
| [64, 4096] | launch-inclusive | eager | 2.972, 3.009, 3.065 | 2.937 / 3.092 | faster,faster,faster | 26.83 | 80.93 |
| [64, 4096] | launch-inclusive | compiled | 1.134, 1.101, 1.137 | 1.093 / 1.166 | faster,faster,faster | 27.08 | 30.19 |
| [64, 4096] | device-only (CUDA graph) | eager | 3.864, 3.920, 3.884 | 3.842 / 3.943 | faster,faster,faster | 3.25 | 12.60 |
| [64, 4096] | device-only (CUDA graph) | compiled | 0.509, 0.495, 0.504 | 0.493 / 0.511 | slower,slower,slower | 3.28 | 1.64 |

| Shape | SoL us | Kernel-sum us (3-session median): eager | compiled | candidate | % SoL: eager | compiled | candidate | graph-replay cand us | cand kernels |
|---|---|---|---|---|---|---|---|---|---|
| [1, 1024] | 0.01 | 9.03 | 0.96 | 2.14 | 0.1 | 0.8 | 0.4 | 2.15 | fill + rek_gelu_tanh_kernel |
| [16, 4096] | 0.52 | 9.42 | 1.12 | 2.77 | 5.5 | 46.6 | 18.7 | 2.86 | fill + rek_gelu_tanh_kernel |
| [64, 4096] | 2.08 | 12.68 | 1.39 | 3.15 | 16.4 | 150.1 | 65.9 | 3.25 | fill + rek_gelu_tanh_kernel |

[1, 1024] compile first-call s [2.53, 1.9, 1.93]
[16, 4096] compile first-call s [0.53, 0.48, 0.51]
[64, 4096] compile first-call s [0.5, 0.48, 0.47]

Verdict text per row: see the first table. Kernel-sum medians come from the torch profiler (60 calls per method). Graph replay of the candidate agrees with its kernel sum within 4 %, so the graph view measures device time, not launch.

## 3. Reading

- Versus the PyTorch eager composite: faster in all 3 sessions and all 3 shapes, launch-inclusive (2.8-3.1x) and device-only (3.4-4.3x). v1's 2.8x is reproduced, now with no contamination flag. Eager runs 9 kernels per call, the candidate 2.
- Versus `torch.compile` of the same composite (one fused kernel): launch-inclusive the candidate is 1.10-1.23x faster, and the 5 % threshold is cleared in 8 of 9 cells (`[1,1024]` session 1 is inconclusive, interval 0.93-1.26). Device-only the candidate is about 2.0-2.2x slower in all 9 session-shape cells.
- The launch-inclusive win over eager is therefore mostly fewer launches. The candidate loses to a compiled fused kernel on device time.
- The candidate pays for a NaN prefill: a fill kernel of about 1.1 us in a 3.1-3.2 us call at `[64,4096]` (per-kernel medians, session 2).
- SoL: at `[64,4096]` the candidate reaches 66 % of the 1008 GB/s bound and the compiled kernel 150 %. Above 100 % means the 2 MiB working set is served from L2, so the DRAM bound does not apply. `[1,1024]` is far below any bandwidth bound (launch and latency bound).

## 3b. Device-only decomposition (T3b, kernel durations only)

Job `t3b-kernels-1`, one timed run, 300 profiled calls per method per shape (torch profiler CUDA events, no profiler during any paired timing). Values are median (p10/p90) in us over the 300 within-run calls. The fill is the NaN prefill of the output, which stays in the contract. Profiler timestamps are quantised near 32 ns, so spreads below that are not resolved.

| Shape | Fill kernel (`vectorized_elementwise`) | Triton kernel `rek_gelu_tanh_kernel` | Candidate sum | torch.compile fused kernel | Triton / compiled | Sum / compiled |
|---|---|---|---|---|---|---|
| [1, 1024] | 0.840 (0.839/0.840) | 1.324 (1.292/1.325) | 2.164 | 0.999 (0.967/1.000) | 1.33 | 2.17 |
| [16, 4096] | 0.838 (0.806/0.839) | 1.967 (1.967/1.999) | 2.805 | 1.128 (1.096/1.129) | 1.74 | 2.49 |
| [64, 4096] | 1.095 (1.094/1.127) | 2.092 (2.060/2.093) | 3.187 | 1.385 (1.384/1.417) | 1.51 | 2.30 |

- The Triton kernel alone is 1.3-1.7x slower than the compiled fused kernel. The fill adds 0.84-1.10 us, so the full call is 2.2-2.5x slower. T3's "about 2x" device-only gap is therefore about one third fill and two thirds kernel.
- Removing the fill would not close the gap. Whether the kernel is slower because of masking, program shape or its tanh form was not tested.
- Correctness passed for the candidate and the compiled function at all 3 shapes in this run.

## 3c. Throttle word 0x400

- `nvml.h` (NVIDIA/go-nvml `gen/nvml/nvml.h`, line 3793): `#define nvmlClocksEventReasonReliability 0x0000000000000400LL //!< Reliability policy is limiting clocks.` Doc: https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html ("The reliability policy is currently limiting the GPU clocks"). The doc page lists no hex values; the value comes from the header. `nvidia-smi -q -d PERFORMANCE` prints the same bit as `Reliability : Active`.
- Probe `t3b-load-1` (30 s load, 87 samples): 0x400 in 86 of 87 samples, the other sample read 0x0 at 2595 MHz before the ramp. SM clock under load 2595-2745 MHz (mean 2741), memory 10251 MHz, power 216-218 W of a 450 W limit, 41-45 C, util 100 %. SW power cap, SW thermal, HW thermal and board limit were `Not Active` in `nvidia-smi -q`.
- Reading: on this card the bit is set whenever the card runs at its top boost bins, not only after our sessions. Clocks are at their maximum, with no power or thermal cap.
- Effect on the numbers: the bit is constant across both methods of a pair and across sessions, so it cannot bias the paired ratios. It could still lower absolute clocks below some unconstrained value. That was not tested (no way to lift the policy here). Absolute microsecond values carry this caveat.

## 4. Limits

- One card, one host, one hour. Sessions are separate processes, not separate hardware or days.
- `[1,1024]` device-only vs compiled hit the graph repeat cap (4000 calls, under 5 ms per block). It is flagged `timer_limited` in all 3 sessions. The ratio is stable (0.465-0.470).
- Compile time is separate: first call 1.9-2.5 s for `[1,1024]` (cold inductor cache per job) and 0.5 s for the other shapes (why the first shape is slower: untested).
- Candidate vs compiled launch-inclusive: both allocate a fresh output per call; compiled adds Python guard cost.
- GPU throttle word after each session: `0x400`, decoded in section 3c (Reliability policy; no power or thermal cap).
- Item 4 (fused residual weighted RMSNorm): no kernel was handed over, not timed.

## 5. Reproduce

`PYTHONPATH=src python -m rek.backends.timing_v2_driver bench2 --job-id <id> --order-seed 1305 --settle-s 5`, then `python -m rek.evaluation.timing_v2 runs/t3/<id>`. Tests: `python -m pytest tests -q -k timing`.

## 3c. Why the emitted Triton kernel is slower on device time (T3c)

Cause: launch geometry, not arithmetic. The emitted kernel runs one program per row. That gives 1 / 16 / 64 CTAs on a 128-SM card, with 8-16 elements per thread (LDG.E.128, 36-40 registers). Inductor tiles the flat tensor: 4 / 256 / 512 CTAs, 2 elements per thread (LDG.E.64, 16 registers). Both kernels use the same libdevice tanh (MUFU.EX2 + MUFU.RCP, one EX2 per element), so the arithmetic is not the cause.

| Step | Change (generated copy only) | us at [1,1024] / [16,4096] / [64,4096] | Gap closed | Max abs error vs float64 |
|---|---|---|---|---|
| base | emitted kernel (control, same job as compiled 1.020 / 1.152 / 1.388) | 1.307 / 1.952 / 2.097 | 0 | 4.77e-07 |
| 1 | column tiles, BLOCK 256, 4 warps | 1.022 / 1.117 / 1.657 (job v1b) | 82 / 104 / 59 % | 4.77e-07 |
| 2 | BLOCK 512, 8 warps | 1.052 / 1.115 / 1.434 (job v2) | 80 / 104 / 91 % | 4.77e-07 |
| 3 | int32 row offset on step 1 | 1.020 / 1.115 / 1.626 (job v2) | 90 / 104 / 64 % | 4.77e-07 |
| 4 | steps 2 + 3 | 1.020 / 1.088 / 1.420 (job v4) | 100 / 108 / 95 % | 4.77e-07 |

No variant changed the numerical error (max abs 4.77e-07 and max normalised error 0.00384 in all of them; 6 shapes, inputs scaled by 3). The fill kernel (NaN prefill, 0.84-1.1 us) is outside this comparison and still adds to the candidate sum. Untested: whether the same geometry rule holds for the other 7 families, and whether a sealed-run emitter change keeps the v1 contract. Method: one timed session per job, 3 s warm-up load, 3 interleaved rounds of 300 profiled calls, same-session compiled kernel as control. A first run without warm-up (job v1) ran the whole session about 1.5x slower, including the fill kernel; it is not used.

## 4. Fused residual RMSNorm (T3d)

Date: 2026-12-16 (09:36-09:50 UTC). Card and stack as above (RTX 4090, WSL2, torch 2.14.1+cu132, triton 3.8.0, driver 617.42). Kernel: the v2 Triton emitter at commit 4a62343 (`rek.triton/2`), IR `out = rmsnorm(x + r) * w [+ b]`, `residual = x + r`; sources in `src/rek/backends/t3d_bundles/`, generated by `t3d_gen.py` (IR checked against a numpy float64 reference, max abs difference 8.9e-16). Raw samples: `runs/t3d/` (git-ignored). Sanitised numbers: `results/t3d_fused_rms_summary.json`. Rows: `PERF-LOG.md`.

Variants: `w` (eps 1e-5, inputs x, r, w) and `wb` (eps 3.7e-6, inputs x, r, w, b). Three sessions per variant (separate ssh jobs, order seeds 1305, 1306, 1307). Protocol as section 2: contamination read 5 s after context creation (0 % in all 6 sessions), 3 s warm-up load per shape, 30 pairs (15 AB / 15 BA), 2,000-sample bootstrap, threshold 1.05, device-only by CUDA-graph replay (paired) and by profiler kernel sums (300 calls). Inputs: standard normal x and r, w = 1 + 0.5 n, b = 0.1 n, seed 20261215.

### 4.1 Launch geometry and envelope

- One program per row: grid `(rows,)`, one block spanning the whole row (BLOCK = next power of two of the width), no column tiling.
- BLOCK 4096 with 8 warps for width 4096 (WARPS_RULE: at least 2048 gives 8); BLOCK 8192 with 8 warps for width 8192. The 4096 block holds 16 elements per thread.
- Grid is 1 / 16 / 64 / 256 / 64 CTAs for the five shapes: [1,4096] uses one SM of 128.
- Emitter envelope: `MAX_ROWS = 64`, `MAX_WIDTH = 4096`. `[256,4096]` and `[64,8192]` are outside it: the unpatched `run` raised `UnsupportedInput: shape outside the supported envelope` in all 6 sessions. Those two shapes were timed with the module constants raised (`MAX_ROWS`, `MAX_WIDTH` set to the shape). Kernel code is unchanged, but the product would refuse these shapes.
- Each call also launches 2 NaN-prefill fill kernels (one per output).

### 4.2 Speed of light and correctness

SoL bytes = (4 * rows * width + width [+ width for b]) * 4: read x, r, w [, b], write out, residual. SoL us = bytes / 1008 GB/s. Values: 0.08 / 1.06 / 4.18 / 16.66 / 8.35 us (`w`), 0.10 / 1.07 / 4.19 / 16.68 / 8.39 us (`wb`). Working sets of 0.1-17 MiB fit the 72 MiB L2 and graph replay reuses the same buffers, so measured device time can beat the DRAM bound (above 100 % SoL); read % SoL as an L2-warm figure, not DRAM efficiency.

Correctness: against numpy float64 at the v1 GPU tolerance (atol 2e-5, rtol 2e-4), both outputs (`out`, `residual`), before timing and again after all timing, all 6 sessions x 5 shapes x 4 methods (candidate, eager, compiled, F.rms_norm): all pass, inputs unchanged. Largest normalised error (limit 1.0): `w` 0.0014, `wb` 0.0035.

Baselines (all return `out` and `residual = x + r`): eager = add, `pow(2).mean`, `rsqrt`, mul by `w` (add `b`), 7 kernels (8 for `wb`); compiled = `torch.compile(eager, dynamic=False)`, 1 fused kernel; F.rms_norm = separate add, `F.rms_norm(h, (width,), w, eps)` (plus a separate `+ b` for `wb`), 2 kernels (3 for `wb`).

### Variant `w` (out = rmsnorm(x+r)*w, eps 1e-5)

Device-only = CUDA-graph replay per call (candidate | eager | compiled | F.rms_norm), 3-session medians, us. Ratio = baseline / candidate (above 1: Triton faster), 3 session medians, worst-case 95 % CI over sessions, verdicts per session (F faster, S slower, I inconclusive).

| Shape | SoL us | Cand dev us | Eager dev | Compiled dev | F.rms dev | Ratio dev eager | Ratio dev compiled | Ratio dev F.rms | % SoL cand (kernel sum) | % SoL compiled |
|---|---|---|---|---|---|---|---|---|---|---|
| [1, 4096] | 0.08 | 3.50 (3.44-3.72) | 7.83 | 1.82 | 3.75 | 2.247 [2.222, 2.264] FFF | 0.527 [0.513, 0.530] SSS | 1.089 [1.082, 1.096] FFF | 2 | 4 |
| [16, 4096] | 1.06 | 3.67 (3.61-3.82) | 12.60 | 1.91 | 3.89 | 3.433 [3.368, 3.462] FFF | 0.522 [0.517, 0.530] SSS | 1.078 [1.074, 1.086] FFF | 29 | 55 |
| [64, 4096] | 4.18 | 4.58 (4.52-4.78) | 14.15 | 2.28 | 4.43 | 3.082 [3.055, 3.114] FFF | 0.501 [0.493, 0.502] SSS | 0.976 [0.964, 0.990] III | 91 | 184 |
| [256, 4096] (outside emitter envelope, limits patched) | 16.66 | 10.87 (10.76-10.98) | 21.48 | 5.61 | 7.98 | 1.976 [1.970, 1.983] FFF | 0.514 [0.482, 0.518] SSS | 0.733 [0.730, 0.735] SSS | 152 | 288 |
| [64, 8192] (outside emitter envelope, limits patched) | 8.35 | 6.88 (6.85-7.00) | 13.18 | 3.40 | 6.69 | 1.915 [1.904, 1.927] FFF | 0.494 [0.490, 0.495] SSS | 0.980 [0.975, 0.982] III | 121 | 240 |

| Shape | Cand launch us | Eager | Compiled | F.rms | Ratio launch eager | Ratio launch compiled | Ratio launch F.rms |
|---|---|---|---|---|---|---|---|
| [1, 4096] | 36.1 (35.4-54.0) | 53.0 | 30.3 | 16.7 | 1.477 [1.457, 1.518] FFF | 0.841 [0.698, 0.869] SSS | 0.457 [0.448, 0.531] SSS |
| [16, 4096] | 42.2 (41.6-92.6) | 66.4 | 33.6 | 21.3 | 1.564 [1.551, 1.594] FFF | 0.785 [0.620, 0.800] SSS | 0.503 [0.466, 0.520] SSS |
| [64, 4096] | 42.8 (42.2-43.9) | 66.9 | 33.0 | 21.4 | 1.554 [1.532, 1.594] FFF | 0.783 [0.765, 0.791] SSS | 0.512 [0.484, 0.521] SSS |
| [256, 4096] (outside emitter envelope, limits patched) | 42.2 (41.5-43.2) | 66.6 | 32.9 | 21.1 | 1.579 [1.559, 1.616] FFF | 0.789 [0.761, 0.800] SSS | 0.511 [0.504, 0.518] SSS |
| [64, 8192] (outside emitter envelope, limits patched) | 42.6 (41.6-43.6) | 66.4 | 33.5 | 21.4 | 1.570 [1.503, 1.580] FFF | 0.778 [0.765, 0.823] SSS | 0.508 [0.503, 0.519] SSS |

Kernel split (session 2, median us per call): fill, fill, Triton | compiled | F.rms_norm kernels

| Shape | Fill | Fill | Triton | Triton / compiled | Cand sum / compiled |
|---|---|---|---|---|---|
| [1, 4096] | 0.83 | 0.83 | 1.89 | 1.02 | 1.91 |
| [16, 4096] | 0.83 | 0.83 | 1.89 | 0.98 | 1.85 |
| [64, 4096] | 1.12 | 1.09 | 2.40 | 1.06 | 2.03 |
| [256, 4096] | 2.37 | 2.37 | 6.24 | 1.08 | 1.90 |
| [64, 8192] | 1.54 | 1.54 | 3.81 | 1.09 | 1.97 |

### Variant `wb` (out = rmsnorm(x+r)*w+b, eps 3.7e-6)

Device-only = CUDA-graph replay per call (candidate | eager | compiled | F.rms_norm), 3-session medians, us. Ratio = baseline / candidate (above 1: Triton faster), 3 session medians, worst-case 95 % CI over sessions, verdicts per session (F faster, S slower, I inconclusive).

| Shape | SoL us | Cand dev us | Eager dev | Compiled dev | F.rms dev | Ratio dev eager | Ratio dev compiled | Ratio dev F.rms | % SoL cand (kernel sum) | % SoL compiled |
|---|---|---|---|---|---|---|---|---|---|---|
| [1, 4096] | 0.10 | 3.95 (3.91-4.03) | 8.78 | 2.09 | 4.75 | 2.228 [2.216, 2.267] FFF | 0.531 [0.525, 0.534] SSS | 1.216 [1.207, 1.223] FFF | 2 | 5 |
| [16, 4096] | 1.07 | 4.14 (4.07-4.26) | 13.96 | 2.03 | 5.27 | 3.382 [3.340, 3.411] FFF | 0.499 [0.495, 0.505] SSS | 1.291 [1.284, 1.296] FFF | 27 | 52 |
| [64, 4096] | 4.19 | 5.13 (5.08-5.26) | 16.03 | 2.49 | 6.30 | 3.133 [3.073, 3.149] FFF | 0.485 [0.481, 0.495] SSS | 1.225 [1.202, 1.237] FFF | 80 | 166 |
| [256, 4096] (outside emitter envelope, limits patched) | 16.68 | 11.38 (11.33-11.55) | 25.13 | 5.95 | 11.56 | 2.207 [2.198, 2.221] FFF | 0.521 [0.485, 0.522] SSS | 1.013 [1.009, 1.015] III | 142 | 265 |
| [64, 8192] (outside emitter envelope, limits patched) | 8.39 | 7.31 (7.27-7.55) | 15.63 | 3.71 | 9.01 | 2.127 [2.113, 2.148] FFF | 0.507 [0.501, 0.524] SSS | 1.236 [1.230, 1.245] FFF | 113 | 218 |

| Shape | Cand launch us | Eager | Compiled | F.rms | Ratio launch eager | Ratio launch compiled | Ratio launch F.rms |
|---|---|---|---|---|---|---|---|
| [1, 4096] | 37.7 (36.3-86.7) | 60.7 | 30.6 | 23.7 | 1.652 [1.615, 1.708] FFF | 0.799 [0.702, 0.812] SSS | 0.650 [0.640, 0.722] SSS |
| [16, 4096] | 43.3 (42.5-44.9) | 76.0 | 33.4 | 30.3 | 1.763 [1.642, 1.792] FFF | 0.769 [0.617, 0.796] SSS | 0.716 [0.706, 0.735] SSS |
| [64, 4096] | 43.2 (42.4-55.2) | 75.0 | 32.8 | 31.1 | 1.742 [1.695, 1.782] FFF | 0.774 [0.762, 0.780] SSS | 0.714 [0.706, 0.728] SSS |
| [256, 4096] (outside emitter envelope, limits patched) | 43.6 (43.1-46.3) | 76.5 | 33.5 | 30.7 | 1.750 [1.706, 1.765] FFF | 0.774 [0.762, 0.794] SSS | 0.711 [0.694, 0.721] SSS |
| [64, 8192] (outside emitter envelope, limits patched) | 42.9 (42.1-46.5) | 75.0 | 33.5 | 30.4 | 1.760 [1.713, 1.791] FFF | 0.780 [0.767, 0.801] SSS | 0.716 [0.701, 0.721] SSS |

Kernel split (session 2, median us per call): fill, fill, Triton | compiled | F.rms_norm kernels

| Shape | Fill | Fill | Triton | Triton / compiled | Cand sum / compiled |
|---|---|---|---|---|---|
| [1, 4096] | 0.83 | 0.83 | 2.37 | 1.12 | 1.91 |
| [16, 4096] | 0.83 | 0.83 | 2.37 | 1.16 | 1.97 |
| [64, 4096] | 1.09 | 1.09 | 3.07 | 1.16 | 1.98 |
| [256, 4096] | 2.43 | 2.34 | 6.98 | 1.25 | 2.11 |
| [64, 8192] | 1.54 | 1.54 | 4.38 | 1.14 | 1.94 |
### 4.3 Reading

- Versus eager: Triton is faster in every cell, launch-inclusive 1.48-1.78x and device-only 1.9-3.4x, intervals clear of 1.05 in all 3 sessions.
- Versus `torch.compile`: Triton is slower in every cell and every session, launch-inclusive 0.77-0.84x and device-only 0.49-0.53x. The compiled kernel is one fused kernel with no NaN prefill.
- Versus F.rms_norm (separate add): device-only mixed. `w`: 1.08-1.09x faster at [1,4096] and [16,4096], inconclusive at [64,4096] and [64,8192], 0.73x at [256,4096]. `wb`: 1.22-1.29x faster at four shapes, inconclusive (1.013) at [256,4096]. Launch-inclusive: slower in every cell (0.46-0.72x).
- Device-only gap to `torch.compile` comes from the prefill, not the kernel. The Triton kernel alone is 0.98-1.09x of the compiled kernel (`w`) and 1.12-1.25x (`wb`); the two NaN fills add 1.7-4.7 us (0.8 us each at small shapes). Candidate sum over compiled: 1.85-2.11x. This matches the gelu finding in section 3b. Fill removal was not tested here (untested); it would change the contract.
- Launch-inclusive, the candidate costs about 42 us per call in a stable state (35-44 us). That is host-bound: the wrapper runs 4-5 input checks, 2 `torch.full`, and a Triton launch with 10 arguments. It is about 10 us more than the compiled call (33 us) and 20 us more than F.rms_norm (21 us). The cause split is untested.
- Host noise: in 5 of 30 session-shape cells at least one candidate launch pair-set read 2-2.5x its usual 42 us (`w` session 1 at [1,4096] 83 us and [16,4096] 102 us; `wb` session 1 [1,4096] eager pair-set 85 us; `wb` session 3 [1,4096] F.rms pair-set 85 us and [16,4096] 105 us). All sit in the first two shapes of a session. Baselines in the same pair-set rose alike (paired), the NVML read was 0 % and no contamination flag was raised, and the ratios stayed in range, but these launch-inclusive absolute medians are host-noise affected. The cause was not tested.
- % SoL (kernel sums): candidate 2 / 29 / 91 / 152 / 121 % (`w`), compiled 4 / 55 / 184 / 288 / 240 %. Values above 100 % are L2-served. [1,4096] is latency bound (one CTA).
- Limits: rows 256 and width 8192 are outside the emitter's envelope; the number shows what the kernel would do, not what the product allows.

## 4b. Prefill and speed of light (T3e)

Date: 2026-12-16 (09:48-10:10 UTC). Same card and stack as section 4. Code: `src/rek/backends/t3e_runner.py`, `t3e_driver.py`, `src/rek/evaluation/t3e_summary.py`; raw samples `runs/t3e/` (git-ignored; sessions `t3e-w-{2,3}`, `t3e-wb-{1,2}`; `t3e-w-1` used a different warm-graph definition and is not used); numbers `results/t3e_prefill_sol_summary.json`.

### 4b.1 Why section 4 showed 152 % and 121 % SoL

Cause: L2 residency. SoL counts DRAM bytes, but T3d replayed a graph of 200 calls on the same input and output buffers. [256,4096] moves 16.8 MB and [64,8192] 8.4 MB per call, far inside the 72 MB L2, so after the first call almost no traffic reached DRAM. Evidence: with the same kernels, rotating through enough distinct buffers to move 200-235 MB per replay (3x L2, `k_cold` calls per graph, outputs kept alive) puts every method at or below SoL: candidate with prefill 81 / 68 %, compiled 101 / 87 % (`w`, [256,4096] / [64,8192]). With same buffers (warm) the same job gives 157 / 128 % (candidate) and 277 / 247 % (compiled), reproducing the section 4 values (152 / 121 and 288 / 240 %). The estimate was right; the warm timing was not a DRAM measurement. The cold compiled value at [256,4096] is 101 % (`w`) and 101 % (`wb`): a 1 % excess is inside the spread of the bandwidth figure (1008 GB/s is the datasheet peak); nothing above that was seen.

Definitions. Cold: one CUDA graph holds `k_cold` calls, each on its own x, r and its own outputs (footprint 201-235 MB; the [1,4096] case is capped at 3072 calls, 201 MB; w and b are shared and stay in L2). Warm: one graph of 200 calls on one buffer set, outputs discarded so they reuse memory. 15 rounds per session, methods shuffled per round, median per call; two sessions per variant, medians of session medians. One run per lane, no identical re-run.

### 4b.2 One change: timing-only variant without the NaN prefill

Change: a copy of the emitted module in which the single line `outs = {... torch.full(..., nan ...)}` is replaced by `torch.empty`. The runner asserts that line occurs once and logs the diff (one line differs). Emitter default and contract unchanged; the variant exists only in the harness (`make_noprefill_source`).

Coverage proof, before any timing, both variants (`w`, `wb`), 2 sessions each: the Triton kernel launched directly into outputs prefilled with NaN, 1e30, -1e30 and 3e38. For each of 10 shapes (the 5 timing shapes plus [3,1000], [5,3000], [1,1], [64,129], [7,4095]) the four outputs are bitwise identical, contain no NaN or infinity, and contain none of the sentinels. The torch.empty module, run after freeing blocks poisoned with each sentinel (the caching allocator reuses them), is bitwise equal to the NaN-prefill module and passes the float64 check (atol 2e-5, rtol 2e-4) on both outputs. All 10 shapes pass in all 4 sessions. Every element is written (the kernel masks `cols < n_cols` and stores both outputs on every program). Limits for both modules were raised to 4096 rows and 8192 columns, as in section 4.

### 4b.3 Timing, variant `w`

Per call, us (% of DRAM SoL), medians of 2 sessions. Ratio = candidate / compiled (above 1: Triton slower).

| Shape | SoL us | Cand prefill cold | Cand no-prefill cold | Compiled cold | F.rms cold | Ratio no-prefill / compiled cold | Cand prefill warm | Cand no-prefill warm | Compiled warm | F.rms warm | Ratio no-prefill / compiled warm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [1, 4096] | 0.08 | 3.19 (3) | 1.84 (4) | 1.81 (5) | 3.68 (2) | 1.021 | 3.11 (3) | 1.74 (5) | 1.69 (5) | 3.54 (2) | 1.030 |
| [16, 4096] | 1.06 | 3.76 (28) | 2.65 (40) | 2.65 (40) | 4.61 (23) | 1.001 | 3.24 (33) | 1.77 (60) | 1.80 (59) | 3.69 (29) | 0.979 |
| [64, 4096] | 4.18 | 7.32 (57) | 5.67 (74) | 5.64 (74) | 7.21 (58) | 1.005 | 4.21 (99) | 2.25 (185) | 2.10 (199) | 4.22 (99) | 1.076 |
| [256, 4096] | 16.66 | 20.69 (81) | 16.73 (100) | 16.53 (101) | 18.51 (90) | 1.012 | 10.60 (157) | 6.16 (271) | 6.01 (277) | 7.87 (212) | 1.025 |
| [64, 8192] | 8.35 | 12.34 (68) | 9.50 (88) | 9.58 (87) | 11.83 (71) | 0.992 | 6.54 (128) | 3.68 (227) | 3.38 (247) | 6.45 (129) | 1.087 |

### 4b.4 Timing, variant `wb`

Per call, us (% of DRAM SoL), medians of 2 sessions. Ratio = candidate / compiled (above 1: Triton slower).

| Shape | SoL us | Cand prefill cold | Cand no-prefill cold | Compiled cold | F.rms cold | Ratio no-prefill / compiled cold | Cand prefill warm | Cand no-prefill warm | Compiled warm | F.rms warm | Ratio no-prefill / compiled warm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [1, 4096] | 0.10 | 3.66 (3) | 2.31 (4) | 2.24 (4) | 4.56 (2) | 1.033 | 3.54 (3) | 2.19 (4) | 2.00 (5) | 4.46 (2) | 1.096 |
| [16, 4096] | 1.07 | 4.22 (25) | 3.14 (34) | 2.83 (38) | 5.80 (18) | 1.110 | 3.72 (29) | 2.26 (48) | 1.99 (54) | 4.91 (22) | 1.136 |
| [64, 4096] | 4.19 | 7.41 (57) | 6.04 (69) | 5.83 (72) | 8.93 (47) | 1.036 | 4.82 (87) | 2.86 (146) | 2.39 (176) | 5.92 (71) | 1.199 |
| [256, 4096] | 16.68 | 21.31 (78) | 16.96 (98) | 16.53 (101) | 21.97 (76) | 1.026 | 11.28 (148) | 6.82 (245) | 6.28 (265) | 11.21 (149) | 1.085 |
| [64, 8192] | 8.39 | 12.71 (66) | 9.87 (85) | 9.78 (86) | 14.46 (58) | 1.009 | 7.17 (117) | 4.27 (196) | 3.70 (226) | 8.68 (97) | 1.154 |

### 4b.5 Reading

- Gap closed (share of the prefill-over-compiled gap that removal removes, `w`, cold): 97 / 100 / 98 / 95 / 103 % at the five shapes; warm 96 / 103 / 93 / 97 / 91 %. For `wb` cold 95 / 78 / 87 / 91 / 97 %, warm 88 / 84 / 80 / 89 / 84 %.
- Cold, `w`: no-prefill Triton is within 0.8-2.1 % of compiled (0.992-1.021). Cold, `wb`: 0.9-11 % slower (1.009-1.110; [16,4096] 1.110 is the worst). Warm, no-prefill is 0.98-1.20x of compiled: the same kernel, but compiled has a lower fixed cost when everything sits in L2.
- Prefill share: with prefill the candidate is 1.25-1.77x of compiled cold and 1.76-2.01x warm (`w`). The two fills are the whole of the T3d gap; the Triton kernel itself is at parity cold.
- Versus F.rms_norm (two kernels, separate add): no-prefill Triton is faster in every cell, cold 0.50-0.90x of its time, warm 0.46-0.78x. This is a change from section 4, where the prefilled candidate was only 0.73-1.09x.
- Cold SoL for the best methods is 85-101 % at the two large shapes; small shapes are latency bound (4-5 % at [1,4096], 34-40 % at [16,4096]). Cold values above 100 % were not found beyond 101 % (compiled, [256,4096]).
- Contract: dropping the prefill would remove the guarantee that an unwritten element reads as NaN. Coverage shows no element is left unwritten for these shapes and 5 extra widths, but it does not prove the same for other families or layouts (untested); the emitter default is unchanged, so this is evidence for a contract decision, not a change.
- Limits: [256,4096] and [64,8192] are outside the emitter envelope (as in section 4). Launch-inclusive host cost (about 42 us) was not re-measured; CUDA-graph device time only. GPU before every session: 2595 MHz, 36-37 C, 0 % util; after: 2730 MHz, throttle 0x400 (Reliability).

# REK-90 Research Milestone 1: Gated MLA CPU Discovery, Schedule Search, and Fresh-Shape Evaluation

## 1. Purpose and Relation to the Baseline

`src/rek/mla_probe.py` is a small, fixed-dimension (`tokens=7, model=16, heads=2, latent=8`) synthetic CPU demo verifying float32 absorbed MLA against an explicit float64 reference and running an inline gate-type probe. It leaves `src/rek/mla_probe.py` untouched (`sha256: 7ed2fdc4aad8d3daecff71ac11de5bcc713bb131e9228fa6b15f0cf6ff10b87d`).

`src/rek/neon90.py` implements REK-90 Milestone 1 as a reproducible CPU research instrument that demonstrates how REK meaningfully improves on a frozen standalone schedule on gated Multi-Head Latent Attention (MLA) with a shared unrotated NoPE key slice:

1. **Explicit float64 reference & SPEC numerical gates:** Every float32 candidate output is validated via `rek.contracts.compare(expected_f64, actual_f32, path="cpu")` using unchanged SPEC 11.2 CPU tolerances (`atol = 2e-6`, `rtol = 2e-5`), no-input-mutation checks, and SHA-256 framed digests (`rek.contracts.framed_digest` / `record_digest`).
2. **Disjoint probe gate discovery with declared visibility:** Declares `O2_partial_weights_blackbox_gate` visibility (attention weights public; true gate mode and `wg` hidden inside an opaque `GateOracle` returning pre-`wo` gated float32 outputs). Rejects leaked `wg` in public weights, logs every oracle query digest, enforces disjoint probe vs. held-out input digests, recovers `"channel"`, `"head"`, and `"none"` gates, and rejects a forced wrong-hypothesis negative control.
3. **Latent vs. expanded float32 schedule catalog & negative controls:** Implements 7 valid float32 schedules spanning absorbed latent and materialized expanded K/V algorithms plus 2 deliberately wrong negative controls (`control_wrong_shared_key_dropped`, `control_wrong_causal_shift`) retained in the experiment history.
4. **Bounded measured optimization search with CPU characterization:** Characterizes the host CPU (`arm64`, 256×256 SGEMM GFLOP/s, 4 MB memcpy GB/s, timer resolution) and analytical workload FLOPs/KV bytes, searches all 9 candidates on 4 development workloads (2 prefill, 2 decode) with strictly separate validation and timing inputs, measures valid candidates using randomized balanced AB/BA paired warm blocks (`rek.evaluation.timing_stats.analyze_shape`), retains every winner, loser, and failure in `experiment_history`, and freezes a deterministic selection policy (`policy_digest`) before touching fresh evaluation shapes.
5. **Fresh-shape evaluation with separate scoring:** Compares `frozen_standalone_latent_loop` against the frozen REK-selected policy on 6 unseen held-out shapes (3 prefill + 3 decode across all 3 gate modes), scoring **correctness** and **throughput >= 90% of the fastest correct measured comparator** separately per workload.

## 2. Reproducible Commands (Fresh Checkout)

Create a fresh virtual environment from the repository root:

```sh
uv venv --python 3.11.12 .venv
uv pip install -p .venv/bin/python -e . numpy==2.4.6 pytest==9.2.0
```

Run the REK-90 and untouched baseline tests (32 tests total):

```sh
.venv/bin/python -m pytest -q tests/test_neon90.py tests/test_mla_probe.py
```

Regenerate JSON evidence into untracked `runs/` (preserving both checked-in reports `results/neon90.json` and `results/neon90-seed-99137.json`):

```sh
mkdir -p runs
.venv/bin/python -m rek.neon90 > runs/neon90.json
.venv/bin/python -m rek.neon90 --seed 99137 > runs/neon90-seed-99137.json
```

> **Note on timing variability:** Workload inputs, reference outputs, validation errors, and probe digests are deterministic per seed, whereas measured latencies, variance, speedups, timestamps, and top-level report digests are variable across runs and hosts due to OS scheduling, frequency scaling, and BLAS threading.

## 3. Visibility and Anti-Leakage Boundaries

| Boundary | Enforcement | Recorded Evidence |
|---|---|---|
| Gate probe vs. held-out inputs | Separate SHA-256 derived PCG64 seeds; `GateOracle` logs queried digests; `discover_gate_from_probes` raises `ContractError` if `wg` is present in `public_weights` | `probe_discovery.cases[*].inputs_disjoint == true`, `oracle_only_saw_probes == true` |
| Dev search shapes vs. fresh evaluation shapes | `shape_signature(w)` disjointness asserted before search starts (`ContractError` on overlap) | `visibility_contract.optimization_search.dev_shapes_disjoint_from_fresh == true` |
| Validation inputs vs. timing inputs | Separate seeded streams per workload; digest equality raises `ContractError` | `input_digests.validation_timing_disjoint == true` for all dev and fresh workloads |
| Policy freeze before fresh evaluation | `frozen_policy` and `policy_digest` computed strictly from dev search before any fresh workload is generated or measured | `visibility_contract.optimization_search.policy_frozen_before_fresh_eval == true` |

## 4. Measured Results (`results/neon90.json`)

Observed host (`2026-12-19`, seed `20261219`, `30` paired blocks / 15 AB + 15 BA per fresh comparison, `20` warmups, `2000` bootstrap resamples, total wall time `13.03 s`):
- **CPU:** `arm64`, `macOS-27.0`, 10 cores, Python `3.11.12`, NumPy `2.4.6`, `perf_counter` resolution `41.67 ns`
- **Microbench:** 256×256 float32 SGEMM `1131.0 GFLOP/s` (`29.7 us`), 4 MB memcpy `138.3 GB/s` (`57.8 us`), ridge point `8.18 FLOPs/byte`
- **Report digest:** `f0c762616facbee2000a54103a1f0d6c8b69d1f30eeab15a090ebe999ebb451d`
- **Policy digest (frozen pre-eval):** `2386fe12a179f57581867bc96c4e79d1e157d4f43c32cd5a09a984536aa57deb`

### 4.1 Probe Gate Discovery (`O2_partial_weights_blackbox_gate`)

| Case | True Gate | Inferred | Hypothesis Used | Disjoint | Held-out `compare` (`cpu`) | Max Norm Error | Expected Pass | OK |
|---|---|---|---|---|---|---:|---|---|
| `probe_channel_gate` | `channel` | `channel` | `channel` | yes | PASS | `0.0082` | yes | yes |
| `probe_head_gate` | `head` | `head` | `head` | yes | PASS | `0.0026` | yes | yes |
| `probe_none_gate_control` | `none` | `none` | `none` | yes | PASS | `0.0025` | yes | yes |
| `probe_wrong_hypothesis_negative` | `channel` | `channel` | `head` (forced) | yes | FAIL (`numeric_mismatch`) | `211,946.9` | no | yes |

### 4.2 Dev Search Outcome & Frozen REK Policy

Bounded dev search executed `36` trials (`4` dev workloads × `9` candidates). All `8/8` negative control trials failed `rek.contracts.compare(..., path="cpu")` and were retained as `rejected_negative_control`. The policy frozen from dev measurements selected:
- **`prefill` -> `expanded_blocked_causal_32`** (expanded K/V + fused input projection + 32-token query-blocked causal attention; reduces quadratic attention dimension from `2L` to `d_c + d_v` and skips strictly future key blocks).
- **`decode` -> `latent_fused_2d_gemm`** (absorbed latent + fused input projection + flattened 2D SGEMM contractions; avoids materializing K/V over the cached prefix `S`).

### 4.3 Fresh Held-Out Shapes: Frozen Standalone vs. REK-Selected

| Fresh Workload | Mode | Gate | Fastest Correct Comparator | Standalone Correct | Standalone Ratio vs Fastest | Standalone >=90% | REK-Selected Schedule | REK Correct | REK Ratio vs Fastest | REK >=90% | REK vs Standalone Paired Speedup [95% CI] |
|---|---|---|---|---|---:|---|---|---|---:|---|---|
| `fresh_prefill_t160_h8_l96_ch` | prefill | channel | `expanded_blocked_causal_32` (`730.1 us`) | yes | `0.576` | no | `expanded_blocked_causal_32` | yes | `1.000` | yes | `1.73x` `[1.66, 1.79]` (`faster_in_session`) |
| `fresh_prefill_t256_h8_l128_hd` | prefill | head | `expanded_blocked_causal_32` (`1389.3 us`) | yes | `0.524` | no | `expanded_blocked_causal_32` | yes | `1.000` | yes | `1.98x` `[1.91, 2.13]` (`faster_in_session`) |
| `fresh_prefill_t224_h6_l112_no` | prefill | none | `expanded_blocked_causal_32` (`923.5 us`) | yes | `0.585` | no | `expanded_blocked_causal_32` | yes | `1.000` | yes | `1.75x` `[1.65, 1.96]` (`faster_in_session`) |
| `fresh_decode_s256_q1_h8_l96_ch` | decode | channel | `latent_fused_2d_gemm` (`48.2 us`) | yes | `0.299` | no | `latent_fused_2d_gemm` | yes | `1.000` | yes | `3.60x` `[3.47, 3.70]` (`faster_in_session`) |
| `fresh_decode_s384_q1_h8_l128_hd` | decode | head | `latent_fused_2d_gemm` (`62.7 us`) | yes | `0.361` | no | `latent_fused_2d_gemm` | yes | `1.000` | yes | `2.63x` `[2.40, 2.77]` (`faster_in_session`) |
| `fresh_decode_s512_q4_h6_l112_no` | decode | none | `latent_fused_2d_gemm` (`99.4 us`) | yes | `0.408` | no | `latent_fused_2d_gemm` | yes | `1.000` | yes | `2.49x` `[2.37, 2.59]` (`faster_in_session`) |

**Separate Aggregate Scores (6 Fresh Workloads):**
- **Frozen standalone (`frozen_standalone_latent_loop`):** Correctness `6/6`, Throughput >=90% `0/6` (min ratio `0.299`, median `0.466`).
- **REK-selected frozen policy:** Correctness `6/6` (worst `max_norm_error = 0.171 < 1.0`), Throughput >=90% `6/6` (min ratio `1.000`, median `1.000`), `faster_in_session` on `6/6` workloads, `any_timer_limited_flag = false`.
- **Negative controls across dev + fresh + probe:** `100%` rejected (`8/8` dev trials, `12/12` fresh trials, `1/1` probe wrong-hypothesis control).

### 4.4 Single-Schedule Ablation (Why Regime Selection Matters)

No single frozen schedule from the catalog clears the >=90% throughput gate across both prefill and decode:
- `expanded_blocked_causal_32`: `6/6` correct, `3/6` >=90% (wins all 3 prefill; drops to `0.733` on decode).
- `expanded_blocked_causal_64`: `6/6` correct, `3/6` >=90% (min `0.769`).
- `latent_fused_2d_gemm`: `6/6` correct, `3/6` >=90% (wins all 3 decode; drops to `0.487` on prefill).
- `expanded_fused_batched`, `latent_batched_3d`, `frozen_standalone_latent_loop`, `expanded_loop`: `6/6` correct, `0/6` >=90%.

### 4.5 Alternate-Seed Evidence (`results/neon90-seed-99137.json`)

An independent alternate-seed run (`--seed 99137`, wall time `11.83 s`, policy digest `9a3458d674b4bd7f82ed4c7f4c26b37d9ca93d444e9c9abf762feb89e3e36f3d`, report digest `43ee98fe7064a463897684aed9660ed5ecc9fb095c2661979a093d9b2c39a6de`) is checked in at `results/neon90-seed-99137.json` using the exact same source (`neon90_source_sha256: 6346602ada155ca7d10d2f36122957e5175615550e651e0adc418c46061c8f7e`) and fresh derived weights/inputs:

- **Probe discovery:** `3/3` positive modes recovered and passed `rek.contracts.compare(..., path="cpu")`, `1/1` wrong-hypothesis negative control rejected (`probe_discovery_all_ok = true`).
- **Frozen dev policy:** Selected the same regime split (`prefill -> expanded_blocked_causal_32`, `decode -> latent_fused_2d_gemm`), with `all_negative_controls_rejected = true` and `any_timer_limited_flag = false`.
- **Fresh held-out scores (6 workloads):**
  - `frozen_standalone_latent_loop`: Correctness `6/6`, Throughput >=90% `0/6` (min ratio `0.294`, median `0.470`).
  - `rek_selected`: Correctness `6/6`, Throughput >=90% `6/6` (min ratio `1.000`, median `1.000`), `faster_in_session` vs. frozen standalone on `6/6` workloads.
  - Single-schedule ablation: `expanded_blocked_causal_32` (`3/6` >=90%, min `0.736`), `expanded_blocked_causal_64` (`3/6` >=90%, min `0.703`), `latent_fused_2d_gemm` (`3/6` >=90%, min `0.464`), all other single schedules (`0/6`).

Timings remain variable between runs (even on the same host and seed), so exact microseconds and paired CIs should be read as session-specific measurements rather than fixed constants.

## 5. Limitations and Explicit Scope Boundaries

- **CPU NumPy/BLAS only:** Executed on one local `arm64` macOS CPU host using NumPy/Accelerate BLAS. No NVIDIA GPU, CUDA, Triton, or Etched accelerator access, compilation, or measurement exists in this milestone.
- **Reduced synthetic dimensions:** Model width `64–80`, heads `6–8`, latent `96–128`, sequence length `<= 516`, float32 candidate vs. float64 reference. Full-scale LLM shapes, paged KV caches, bf16/fp16/fp8 dtypes, and rotary position embeddings (RoPE) are not yet covered.
- **Single-session timing uncertainty:** Paired latency distributions reflect this single host session (subject to macOS scheduling, frequency scaling, and BLAS threading). Notice higher sample CV on short decode calls when background OS jitter occurs; paired randomized AB/BA blocks mitigate drift, not cross-machine variation.
- **Closed schedule catalog & partial-visibility probe:** Optimization searches a pre-declared 9-schedule NumPy catalog (7 valid + 2 negative controls) rather than open-ended IR/code synthesis or compiled C/SIMD/GPU kernels. Gate discovery operates under declared partial visibility (`O2_partial_weights_blackbox_gate`), not O0 full-kernel black-box recovery.
- **No agent-impact claim:** All search, fitting, and selection are deterministic local Python code. No claim of LLM or autonomous agent impact is made or established here.

## 6. What Remains for Subsequent REK-90 Milestones

1. **Compiled native CPU & GPU backends:** Emit standalone C/SIMD or Triton/CUDA kernels from a typed MLA IR, with hardware placement proofs and matched vendor baselines on authorized GPU hardware (when available; never fabricated on CPU).
2. **Richer MLA semantics and workload stress:** Add RoPE on non-NoPE slices, mixed-batch/ragged sequences, larger sequence lengths (`2k–8k`), cross-host/pinned-thread timing sweeps, and bf16/fp16 error-model annexes.
3. **Continuous crossover modeling:** Replace discrete `mode`-keyed policy selection with a dev-calibrated analytical/empirical crossover model (handling edge regimes like very short prefill or large-batch speculative decode where `T_q / S` sits near the latent/expanded crossover).
4. **Independent blind evaluation & custodian separation:** Move held-out workload generation and judging behind a separate custodian process boundary matching REK v1's procedural/blind isolation protocol.

# Opt-in Paired GPU Profiling: PyTorch SDPA vs. Triton Fused Gated MLA

`src/rek/mla_profile.py` provides a focused, opt-in paired GPU benchmark comparing the verified Triton fused causal latent attention path (`rek.mla_device.run_triton_mla_cuda`) against an optimized PyTorch SDPA comparator (`rek.mla_profile.run_sdpa_mla_cuda`) over the exact same preprojected FP32 input contract. All existing files and tests remain unchanged.

## 1. Comparator Scope and Semantics

Both arms accept identical CUDA C-contiguous FP32 tensors `(q_lat, qs, c, ks, wuv, gate_logits, wo)` plus `(row_offset, scale)` and return a fresh CUDA FP32 output of shape `(query_tokens, model)` with TF32 disabled (`allow_tf32 = False` for both `cuda.matmul` and `cudnn`, restored on exit):

- **Candidate (`triton_fused_mla_fp32`)**: `rek.mla_device.run_triton_mla_cuda` — fuses latent score, shared NoPE key term, causal bound `k_end = min(n_keys, row_offset + q + 1)`, online FP32 softmax, value projection `wuv`, and per-channel sigmoid gating into a NaN-prefilled CUDA buffer, then applies GPU FP32 `torch.matmul(..., wo)`.
- **Baseline (`pytorch_sdpa_mla_fp32`)**: `rek.mla_profile.run_sdpa_mla_cuda` — uses `torch.nn.functional.scaled_dot_product_attention` by exploiting exact dot-product equivalence:
  - Slices `k_end = row_offset + q_len` (`c[:k_end]`, `ks[:k_end]`) as a zero-copy view so strictly future keys beyond `row_offset + q_len - 1` do no work.
  - Concatenates `q_cat = cat(q_lat, qs)` `(1, H, Q, L + Ds)` and `k_cat = cat(c_use, ks_use)` expanded with stride-0 across heads `(1, H, k_end, L + Ds)`, with `v_exp = c_use` expanded to `(1, H, k_end, L)`.
  - Applies exact causal semantics across all three regimes:
    - **`prefill`** (`row_offset == 0`): `is_causal=True, attn_mask=None` (zero mask allocation).
    - **Single-query `decode`** (`q_len == 1`, end-of-cache or mid-cache offset): `is_causal=False, attn_mask=None` (strict future keys already removed by `[:k_end]`).
    - **Multi-query `offset_decode`** (`row_offset > 0, q_len > 1`): explicit additive float32 mask `(1, 1, q_len, k_end)` setting `col > row + row_offset` to `-inf`, `is_causal=False`.
  - Applies batched `torch.matmul(o_lat, wuv)`, per-channel `torch.sigmoid(gate_logits)`, and GPU FP32 `torch.matmul(..., wo)`.

Default shapes (`--shapes all`):
1. `mla_probe_default` (`tokens=7, model=16, heads=2, latent=8, content=6, shared=4, value=5` — odd dimensions & partial tiles)
2. `mla_synthetic_64` (`tokens=64, model=64, heads=8, latent=64, content=16, shared=8, value=16`)
3. `mla_synthetic_256` (`tokens=256, model=64, heads=8, latent=64, content=16, shared=8, value=16`)

Each shape runs `prefill`, end-of-cache single-query `decode`, and multi-query mid-cache `offset_decode` (9 cases total).

## 2. Correctness Gates and Paired Measurement Protocol

1. **Pre-timing validation**: Both arms execute once, synchronize, and are compared independently against the explicit float64 CPU reference (`rek.mla_probe.explicit_reference`) using unchanged `rek.contracts.compare(..., path="gpu")` tolerances (`atol = 2e-5`, `rtol = 2e-4`). If either arm fails on a case, timing is skipped for that case (`timing: null`, `paired_analysis: null`, `timing_skipped_reason: "pre_timing_validation_failed"`, `failure_diagnostics` recorded) and remaining cases continue.
2. **Paired CUDA-event timing**: After warmup (default `20` calls of both arms + synchronize), one equal repetition count `reps` is calibrated to target `>= target_block_ms` (default `5.0 ms`, capped at `10,000`) for the faster arm. Balanced randomized `AB`/`BA` pairs (default `30`: 15 `AB`, 15 `BA`, derived deterministically from `--seed` / `--order-seed`) bracket each arm with `torch.cuda.Event(enable_timing=True)` pairs and synchronize before reading elapsed milliseconds.
3. **Post-timing validation & session statistics**: Both arms are re-validated after timing. Raw pairs feed directly into `rek.evaluation.timing_stats.analyze_shape` (`2,000`-sample seeded bootstrap 95% CI of the median ratio `baseline_sdpa_us / candidate_triton_us`, per-method median/p10/p90 plus mean/std/CV/IQR, and SPEC 13.2 verdicts `faster_in_session`, `slower_in_session`, `inconclusive`, or `insufficient`).
4. **Contamination check**: `nvidia-smi` utilization is sampled before initializing the primary CUDA context so our own context-creation burst does not falsely trip the 10% utilization flag (per [timing-v2.md](timing-v2.md) section 1), while still detecting foreign GPU load.

## 3. Dispatch Limitations and Roofline Abstention

- **Launch-inclusive timing**: CUDA events measure repeated host-dispatched Python calls, combining Python/PyTorch/Triton dispatch overhead, per-call allocations (NaN output prefill in Triton; `torch.cat` and offset mask construction in SDPA), and device kernel time. Device-only isolation (CUDA graphs or CUPTI/Nsight kernel sums) is not performed here.
- **Preprojected FP32 boundary**: Input projections (`wq, wqs, wdkv, wks, wg`), latent absorption (`q @ wuk.T`), and KV cache management sit outside the timed calls.
- **Unprofiled SDPA backend selection**: Runtime flags (`flash_sdp_enabled`, `mem_efficient_sdp_enabled`, `math_sdp_enabled`, `cudnn_sdp_enabled`) are recorded, but the actual dispatched SDPA kernel name is not verified without profiler traces (`profiler_verified: false`).
- **Hardware roofline abstention**: `roofline_claimed` is unconditionally `false` (`roofline_abstention.status == "abstained"`). Small synthetic working sets fit in L2 cache, so neither datasheet DRAM specs nor copy microbenchmarks establish a valid hardware roofline or % speed-of-light claim. Logical tensor sizes are reported separately as estimated logical I/O bytes only, never measured DRAM traffic.

## 4. Reproduce

### CPU-only host (no GPU required)

Runs all CPU parity, offset-decode, negative-control, fake-CUDA paired harness, and blocked-CLI tests; skips the 8 GPU tests gated by `REK_MLA_GPU=1`:

```sh
python -m pytest -q -rs tests/test_mla_profile.py
```

Running the CLI without CUDA prints an honest structured JSON `"status": "blocked"` report (`gpu_executed: false`, `roofline_claimed: false`) and exits `3`:

```sh
python -m rek.mla_profile
```

### Reserved CUDA/Triton GPU host (opt-in)

Use only a reserved CUDA device in the locked GPU environment (`locks/gpu-wsl-rtx4090.txt`). Write regenerated reports to untracked `runs/`:

```sh
REK_MLA_GPU=1 python -m pytest -q -rs tests/test_mla_profile.py
mkdir -p runs
python -m rek.mla_profile --seed 7 --pairs 30 --warmup 20 --target-block-ms 5.0 --shapes all > runs/mla-profile.json
```

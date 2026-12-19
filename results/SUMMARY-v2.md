# REK v2: sanitized results summary (batches A, B and C judged)

This file covers the v2 expansion of 16 December 2026. It sits next to `results/SUMMARY.md` (v1), which stays unchanged. Raw run files, private challenge material, logs and machine details stay local. Lines marked `PENDING` wait for a result that does not exist yet. Result file digests are given so each number can be matched to the custodian's write-once result. Nothing here states a target formula or a family assignment of a sealed batch.

## Verdict

- v2 is not yet an independent result. The numbers below come from the authors' own development sets, own reviews and own timing runs. The independent challenge (batches A, B and C) has been judged; its scores are in the section below.
- Integrity of the v1 bundle chain is now checked with write-once custodian receipts. The v1 final bundle still verifies under the stricter checks (root and file count unchanged, 24 re-executions).
- The v1 timing verdict `inconclusive [contamination]` is explained, and a clean re-measure shows the emitted gelu_tanh kernel 2.8-3.1x faster than the PyTorch eager composite and 1.10-1.23x faster than `torch.compile` when launch cost is included. On device time alone, it was 2.0-2.2x slower than the compiled kernel. After flat tiling the device gap is within about 6 % for silu, gelu_exact and gelu_tanh (one session each).
- The attention family identifier agrees with real torch SDPA on 18 of 18 available float32 configurations.
- Exhaustive float32 certificates exist for three unary families on the CPU path.

## What changed since v1

| Track | Change | Evidence |
|---|---|---|
| T2 | Clean-clone reproduction of v1. `report` made idempotent. `rek audit`, `replay-failure`, 27 stable integrity codes, custodian anchors (seal, results, report intent and report receipts) | `docs/reproduction-v2.md`, `docs/review-v2-t2.md` |
| T3, T3b, T3c, T9 | Contamination cause found. Procedure changed, threshold kept. Paired timing vs eager and `torch.compile`. Device-only decomposition. Flat tiling in the emitter | `docs/timing-v2.md`, `PERF-LOG.md`, `results/timing_v2_summary.json` |
| T8, T8b | Attention family identifier, emitter, validation against real torch SDPA | `docs/attention-v2.md`, `docs/attention-research.md` |
| T10 | Exhaustive and bound-based numerical verification | `docs/verify-research.md`, `results/verify/` |
| T4 | Discovery beyond the v1 catalog (IR v2, bounded composition search, `rek.proto/2` client, Triton emitter) | `docs/research-v2.md`, `docs/v2-notes.md` |
| T1 | Independent challenge custodian `custodian_v2` and its pre-registration | `protocols/v2/` |

Everything, including T1 (`custodian_v2`), is in the integration tree. See README.md for the historical revision mapping.

## Independent evaluation

What is fixed and public (from `custodian_v2/public/` and `protocols/v2/`):

| Batch | Supported | Negative | Total | Commitment (sha256) | Status |
|---|---:|---:|---:|---|---|
| A | 14 | 5 | 19 | `66a2bcffe8dc2424713c23a89d182efe5b23cd162a8d83356dca2d59f6511402` | sealed 2026-12-16 08:22 UTC |
| B | 14 | 5 | 19 | `06d20a4ce2e92adcf2746af03835586300fc66bf8d4d9a981d761d3fa7a6e62c` | sealed 2026-12-16 08:22 UTC |
| C (attention) | 12 | 5 | 17 | `e712f1a840f76eefe584ea04cb87a2857cedb5c1730f666842f2cb6b4f54c9ad` | sealed 2026-12-16 09:01 UTC |
| dev | 5 | 2 | 7 | `d1db6b0bcfe6a347783cfb23cc65a427ad759ba65a4be172fbd1830be0bb96d3` | public |
| attn_dev | 3 | 2 | 5 | `448f12f47e40f6035330fbe2453b707ca19d00f4decd188469a0ae5ddc946c21` | public |

Pre-registration digest: `cfe005e705e3e91d25ee761bab33be81df673383876d4970abe9a3edacff1257`. Denominators never change. Each sealed batch is judged once, with a write-once claim receipt before judging. Pass rule per element: `|actual - expected| <= 2e-5 + 2e-4 * |expected|`, every case, every output.

Results (original score of each batch; no partial credit):

| Batch | Solver / custodian code | Recovered | Wrong | Missed | Correct abstentions | False accepts | Result sha256 |
|---|---|---|---|---|---|---|---|
| A | solver `4a62343`; queries on custodian `29152c6`; judged with `b868eca` | 10/14 | 0 | 4 | 5/5 | 0 | `f856537c19d3b1c5d539025de5ce887167f0befb2d00dc7af4f4557c17210682` |
| C (attention) | solver `017d8d7`; custodian `b868eca` | 10/12 | 0 | 2 | 5/5 | 0 | `482dd25532d890fbd8ac92be6d79e3b1e031ba594d00b648b9d72e3b0ce6a70c` |
| B | repaired solver `3db8bcf`; custodian `617389b` (commitment 5) | 13/14 | 0 | 1 | 5/5 | 0 | `8c5f35da41dd873d5de0f53236325674ad7608593a72b2a9fc04efab20ecb8d3` |

- A and C are scores of the solvers as built before the independent reviews. B is the score of the solver repaired after those reviews. It is the only post-repair held-out result. The two are reported separately and are not pooled.
- No tuning on A beyond its aggregate score. The repair used reviewer findings and the solver's own dev targets only.
- C was queried before the AMENDMENT-3 timing-floor fix (sleep then spin). Query semantics and budgets were identical. C was judged once and is not re-judged.
- B: the judge exit code is inferred as 0 and was not captured. A first launch made 0 queries because of an unquoted path. It was rerun once, and `verify.py` showed no burned state.
- T4 fresh re-review of `3db8bcf` by the independent reviewer: 3/11 fresh adversaries falsely accepted, 0/11 on the old set, controls 3/3 correct. See the review table.

Independent reviews of the solvers (adversarial, by agents other than the authors; known sets were available to the authors afterwards):

| Review | Before repair | After repair | Fresh adversaries |
|---|---|---|---|
| T4 near-grammar false accepts | 2/11 at `4a62343` | 0/11 at `3db8bcf` (known set) 3/11 false accepts (in-grammar 0/3, near-grammar 3/8); controls 3/3 |
| Attention adversarial false accepts | 14/19 at `017d8d7` | 0/19 (known set) 5/11 at `4d49c5f`, controls 0/6; at `bdc4410` 2/11 remain |

- T4 fresh false accepts (all near-grammar): a reduction that drops columns beyond about 2048 at non-power-of-two widths (fails at width 2500 and above); `clamp(rmsnorm, +-8)` on outlier rows; `clamp(x, +-3000) * w` at scale 1000. Max solve time 26.0 s with 5-7 parallel solves.
- A change after batch B records the probed envelope and may add probes. It is not held-out evaluated. Commit `a88f63e` (not held-out evaluated).
- Attention final check at `bdc4410`: 2/11 fresh false accepts remain (log-n scale beyond Lk 512 on the direct path, about 90 on the wire). Both lie outside the declared per-property scale envelope. Clamp and bf16 cases now abstain. Old repros: 0/13 and 0/6. 21/21 wire faults handled.
- The 5/11 fresh attention false accepts come from behaviours beyond the probed envelope: log-n scale beyond the probed Lk, GQA interleaved with G >= 6 (a fix was in progress), and clamp or bf16 effects beyond the probed logits. The attention identifier's claims hold only inside the probed envelope.

Development results (not independent, same author as the solver):

| Set | Result | Source |
|---|---|---|
| T4 own dev oracle | 15/15 supported identified, 7/7 negatives abstained | `docs/v2-notes.md` |
| T1 public dev batch (custodian worker, one run, 58 queries) | 5/5 supported identified, 2/2 negatives abstained | `docs/v2-notes.md` |
| T4 random in-grammar stress, 3 seeds of 30 | 18/30 (tuned seed), 13/30, 13/30; 0 wrong in all three, misses are abstentions | `docs/v2-notes.md` |
| T4 Triton device run at `4a62343` (RTX 4090) | 560/560 cases pass, 0 fail | `results/v2-device/t4e-4a62343.json` |
| T8 attention dev (28 targets) | 17/17 positives right (3 identified, 14 equivalence), 11/11 negatives abstain, median 14.5 queries, max 15 | `docs/attention-v2.md` |
| T8 attention sweep, 400 random targets, seed 23 | 400/400 right, 400/400 emitted kernels match the float64 reference | `docs/attention-v2.md` |

Independence and its limits:

- Procedural separation, not blind. Different agent author for the custodian, one machine, one filesystem, same OS user. A solver process could read secrets stored on that machine. The judge sandbox blocks the solver module from them only while it judges.
- Review rounds of `custodian_v2`, each by a different agent: round 1 `CHANGES REQUIRED` (a judge bypass through forged empty outputs, an element-cap bypass by killing the worker, a single-use burn by a judge crash, a readable generator catalog); round 2 (three sabotage-only paths: signal kill after the claim, stream cap after full read, recursion error on Python 3.11); round 3: batch A safe to judge, with one flaky batch C timing test. Fixes are disclosed in `AMENDMENT-1`, `AMENDMENT-1b`, `AMENDMENT-2` and `AMENDMENT-3`. No batch secret, holdout, tolerance or commitment changed in any amendment.
- Code commitments are refreshed after each fix (`code_commitment.json` to `code_commitment_4.json`; older files are kept as history).
- Leaks disclosed: copies of the batch generator in the temporary directory of the machine (mode 700) and agent transcripts on the same machine; family words and decoy counts in commit `149e733` (test and notes files); batch A, C and attn_dev oracle queries ran from a separate checkout of the custodian code.
- Two negatives per sealed batch at most are row-wise, deterministic and column-permutation equivariant, so only failure to fit separates them from supported targets.

## Timing

Card: RTX 4090 under WSL2, torch 2.14.1+cu132, triton 3.8.0. Target `gelu_tanh`. Three shapes, three independent sessions.

Contamination cause (20 bench starts, 5 per condition): the bench process's own CUDA context creation. Flag rate 2 of 20 overall, including the idle control. Every read fell inside a 0.3 s burst of 4-16 % util that follows context creation. The foreign process held about 9.4 GB and stayed idle.

Procedure change, threshold unchanged: the 10 % utilisation rule is read 5 s after context creation, not about 1 s after. The threshold is still 10 %. Old-position reads in the 3 timed sessions were 0 %, so every verdict stands under both procedures. The v1 verdict in `results/SUMMARY.md` is not rewritten.

Paired results (30 pairs, 15 AB and 15 BA, 2,000-sample bootstrap, threshold 1.05). Ratio = baseline / candidate, 3 session medians; above 1 means the Triton kernel is faster.

| Shape | View | vs eager | vs `torch.compile` |
|---|---|---|---|
| [1, 1024] | launch-inclusive | 2.79-2.91 (3 of 3 faster) | 1.13-1.23 (2 faster, 1 inconclusive) |
| [1, 1024] | device-only (CUDA graph) | 4.20-4.26 (3 of 3 faster) | 0.465-0.470 (slower, timer-limited) |
| [16, 4096] | launch-inclusive | 3.00-3.10 (3 of 3 faster) | 1.11-1.16 (3 of 3 faster) |
| [16, 4096] | device-only | 3.38-3.46 (3 of 3 faster) | 0.448-0.451 (slower) |
| [64, 4096] | launch-inclusive | 2.97-3.07 (3 of 3 faster) | 1.10-1.14 (3 of 3 faster) |
| [64, 4096] | device-only | 3.86-3.92 (3 of 3 faster) | 0.495-0.509 (slower) |

- The launch-inclusive win over eager is mostly fewer launches (2 kernels against 9).
- Device-only decomposition (one run, 300 profiled calls per method): the NaN prefill adds 0.84-1.10 us; the Triton kernel alone is 1.3-1.7x slower than the compiled fused kernel.
- Cause of the gap (T3c): launch geometry. The v1 emitter runs one program per row (1 / 16 / 64 programs on a 128-SM card). The compiler tiles the flat tensor. Arithmetic is the same.
- Flat tiling (T9) in the emitter for silu, gelu_exact and gelu_tanh, one timed session. Triton kernel time against the compiled kernel, flat / compiled: 0.94-1.03 over all 9 family-shape cells. The v1 per-row kernel was 1.07-1.69 over the same cells. Correctness: 48 cases x 2 emitters x 3 families against float64, max abs error unchanged (4.77e-07, 4.77e-07, 1.91e-06). The NaN prefill still adds 0.8-1.1 us to the full call.
- Throttle word `0x400` (NVML clocks event reason: reliability policy). It is set in 86 of 87 samples of a 30 s load probe at the top boost bins, with no power or thermal cap active (216-218 W of 450 W, 41-45 C). It is constant across both methods of a pair, so it cannot bias paired ratios. Absolute microseconds carry this caveat.
- Fused residual RMSNorm (T3d) and prefill study (T3e): the SoL above 100 % in T3d was L2 residency (a 200-call graph on one buffer set). With enough distinct buffers every method sits at or below SoL. A variant without the NaN prefill matches cold `torch.compile` within 0.99-1.02x for the weight-only target. The default contract keeps the prefill. Tables: `docs/timing-v2.md` sections 4 and 4b, `results/t3d_fused_rms_summary.json`, `results/t3e_prefill_sol_summary.json`.
- GELU tail fix (T10b, T10c): max error 0.5 ULP on all 2^32 float32 inputs for gelu_exact and gelu_tanh. gelu_exact device time rose by 3 %, 3 % and 14 % at the three shapes. Accepted for accuracy.
- Plain row-reduction kernels (rms, layer) were not re-timed.

## Verification

CPU only. All numbers are for the v1 emitted CPU source on one machine.

| Family | Inputs checked | Inputs with error > 1 ULP | Max abs error | v1 CPU tolerance failures |
|---|---|---|---|---|
| silu | all 2^32 float32 | 0 | 9.5e-07 | 0 |
| gelu_tanh | all 2^32 float32 | 7,646,409 | 2.4e-07 | 0 |
| gelu_exact | all 2^32 float32 | 10,173,999 | 2.4e-07 | 0 |

- GELU tail finding: `1 + erf(z)` and `1 + tanh(u)` cancel for negative x. Errors above 1 ULP start at x = -5.96 (gelu_exact) and x = -5.47 (gelu_tanh). The output is already -0.0 where the true value is a normal float32, from x = -8.33 and x = -7.19. The absolute error stays below 2.4e-7, so the contract tolerance holds. Cancellation-free forms exist (`erfc`, `exp`).
- Specials: NaN propagates. +inf maps to +inf. -inf maps to NaN, where the limit is -0.0.
- Failing-proof witness: `x / sqrt(x*x + eps)` against `x * (1 / sqrt(x*x + eps))` at eps = 1e-5 differ on 1,240,978,496 of 2^32 float32 inputs (28.9 %), always by 1 ULP. Decided by enumeration in 51 s.
- Norm bound: hand-derived float32 bound for layer norm. Adversarial sweep of 2,520 near-constant rows, 0 violations of the bound. The naive two-pass kernel fails the GPU tolerance on 953 rows and the bound predicts all of them. The compensated kernel (current Triton body) fails none.
- SMT was not run (no solver installed, metered link).

## Attention

- 17/17 dev positives right (3 identified, 14 equivalence), 11/11 negatives abstain, median 14.5 and max 15 queries, measured at the final commit. The shift from identified to equivalence came from the per-property envelope repair. Random sweep: 400/400.
- Real torch SDPA on the 4090 (head_dim 16, budget 24): 18/18 available float32 configurations agree on scale, causal alignment, window, head map and softcap. 7/7 float16 and bfloat16 configurations abstain. One cuDNN backend was unavailable and is not counted. flash-attn was not installed and was not run.
- Findings on real SDPA: `is_causal` is top-left for Lq != Lk on the math and efficient backends. A boolean mask with fully masked rows returns zero.
- The Triton emitter ran on device for 3 specs only.

## Integrity

- T2 review: 4 rounds by independent reviewers. Round 1 found 1 blocker (a deleted manifest re-anchors a tampered bundle), 5 major and 4 minor findings. Rounds 2 and 3 each found one remaining bypass (legacy-bundle laundering, crash-recovery laundering). Approved at `5f833be`, 389 passed. The round 4 report was not re-read for this draft.
- Tests: 270 passed and 22 skipped at v1; 309 after T2; 372 after T2c; 389 at T2 approval; full `v2-expansion` suite 645 passed, 38 skipped, 0 failed at `ee386b6` (as reported by the coordinator; not re-run here).
- The v1 final bundle under the new checks: `audit` ok, `replay --verify --strict` VERIFIED, root and 197-file count unchanged, 24 re-executions, anchor status `anchored` for seal and results.
- A v1 defect was found and fixed: `report` was not idempotent and rebuilt the manifest over files on disk.
- T4 review: 3/11 fresh false accepts at `3db8bcf`; details under Independent evaluation.

## Limitations and disclosures

1. Grammar depth: the plan and the public pre-registration say depth <= 6. Fused residual weighted RMSNorm with bias has depth 8 under the leaf = 0 counting. The solver accepts depth up to 10 and never rejects a fit for depth. The public constant stays 6.
2. Timing-test loosening: the custodian timing test took the best of 2 measurements before AMENDMENT-3. That amendment replaced the plain sleep with sleep-then-spin and went back to one measurement.
3. Batch C timing test is flaky: 2 of 8 runs failed before the fix, 8 of 8 passed after it at load averages 46-138. The fix was measured on a throwaway root.
4. One author per track: each solver, emitter and its dev set share an author. The sweeps reuse the dev targets' library code. Only the T1 sealed batches have a different author, and they are not blind.
5. One machine, one card, one host. Timing sessions are separate processes, not separate days or hardware. Load average on the build machine reached about 200.
6. T4 stress: 13/30 and 18/30 recovery. Misses abstain; none was wrong. Constants deep inside non-invertible context and two-branch compositions are not covered.
7. T4 reference and solver share one IR evaluator in the stress runs; those runs measure search coverage, not reference independence.
8. Every T10 certificate holds for one machine, one numpy and libm build and one source digest. It says nothing about the Triton path. The norm bound is derived by hand, not machine-checked.
9. T8: windows longer than the long probe and softcaps above about 1e4 are reported as bounds. Verification uses 3 random calls.
10. The throttle bit `0x400` limits how far absolute microseconds generalize.
11. The v1 verdict and the v1 summary are kept as written.

## Reproduce

Clean clone, CPU track (Python 3.11, `uv`):

```sh
git clone https://github.com/modimorph/REK.git rek-clean && cd rek-clean
git checkout research/rek90-integration
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -e '.[test,verify,cpu-fast]'
.venv/bin/python -m rek doctor --device cpu --json
.venv/bin/python -m pytest -q
```

Per track (run the CPU lines in the venv above):

| Track | CPU | GPU |
|---|---|---|
| T2 | `rek dev --suite v1 --device cpu --seed 82 --run runs/dev`; `rek audit --run runs/dev`; `rek replay --run runs/dev --verify --strict`; `rek replay-failure --run runs/dev`; `python custodian/cli.py anchors --private private --run runs/<id>` | none |
| T3, T9 | `python -m pytest tests -q -k timing` | `python -m rek.backends.timing_v2_driver bench2 --job-id <id> --order-seed 1305 --settle-s 5`, then `python -m rek.evaluation.timing_v2 runs/t3/<id>`; flat tiling: `python -m rek.backends.elementwise_gap_driver --job-id <id> --settle-s 5` |
| T8 | `PYTHONPATH=src python -m rek.attn.dev`; `PYTHONPATH=src python -m rek.attn.dev --sweep 400 --seed 23` | `python -m rek.attn.real_libs_remote device`; `python -m rek.attn.real_libs_remote real` |
| T10 | `python -m pytest tests/verify -q`; `python -m rek.verify.exhaustive --domain float32_all --workers 10`; `python -m rek.verify.witness`; `python -m rek.verify.normbound` | none |
| T4 | `python -m pytest -q tests/v2`; `python -m rek.v2.stress`; `python -m rek v2-solve --worker-cmd "<cmd>" --out <dir>` | `REK_GPU=1 python -m pytest -q tests/v2/test_emit_triton2.py` |
| T1 | `python -m pytest tests/custodian_v2 -q`; `python custodian_v2/verify.py` | none |

GPU commands read the SSH and WSL settings from `private/gpu.json`, which is git-ignored and which you create yourself (the README shows the fields). Without it every GPU step reports `blocked`. Set `PYTHONPATH=src` for module runs. Use the tested stack in `locks/gpu-wsl-rtx4090.txt`.

Sealed batches A, B and C cannot be re-run: each is single-use, and their secrets stay with the custodian. Only the public dev batches (`dev`, `attn_dev`) can be queried again, with `python3 -I custodian_v2/oracle_worker.py --batch dev` or `--batch attn_dev` as the `--worker-cmd`.

## Costs

No paid resources. Compute was the operator's own laptop and an RTX 4090 PC. No cloud service, API or rented device was used. Model use was a coordinator session and scoped subagents; token prices are unknown, so they are not counted as free. No package was downloaded for T10 beyond the existing locks. External research in v2 was read from public documentation and papers listed in `docs/attention-research.md` and `docs/verify-research.md`.

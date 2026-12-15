# REK v1 first sealed run: sanitized results summary

This file is a sanitized copy of the run's `REPORT.md` plus the disclosures the operator handoff needs. Raw run files, private challenge material, logs and machine details stay local.

## Verdict

- Run `final-20261215T214629Z`, created 2026-12-15 21:46:29 UTC, about 59 minutes after the build started (20:47:37 UTC). Build finished well inside the six-hour checkpoint.
- Question for hour six (SPEC 0): yes, within this closed-set suite. With at most 5 queries per target (53 in total), the investigator recovered all 12 supported targets, including 8 continuous epsilons (worst relative error 1.1e-7). It abstained on all 4 unsupported controls with a residual counterexample. It emitted 12 custom Triton kernels that pass all 192 holdout matrices each on the RTX 4090. A fresh process re-executed all 12 sealed CPU sources bit for bit.
- **Original score (frozen code, commit 0d3e26b): 95/100, grade `partial`.** E11 earned 0, because the frozen step order ran `replay --verify` before `report` built the manifest, and replay exited 4. All other rows passed. The independent check review-02 recomputed this on a copy of the run.
- **Updated score after a reporting-only fix (commit c5c9d41): 100/100, grade `strong`.** SPEC 0.3 asks to keep the original score and report the update separately, so both appear here. Both are self-computed by one author and stay provisional until the independent audit in issue #1.

## Disclosures that qualify the grade

1. **Post-evaluation code change (replay and report code; it changed the score).** The first `replay --verify` after evaluation exited 4 with "manifest missing", because `report` builds the manifest and the step order ran replay first. Commit `c5c9d41` changed four files: `src/rek/__main__.py`, `src/rek/evaluation/pipeline.py`, `src/rek/evidence/report.py` and `src/rek/evidence/store.py`. Replay now records a missing manifest as "not built yet", and replay output is written to `replay/`, outside the manifest. This happened after the sealed evaluation. Decisions, the seal, the custodian receipts and the judged results were not changed. The event chain records this as `post_evaluation_code_change`, with the committed solver tree, the current tree and the changed files. The final replay after the report verified the manifest, chain and seal (197 files, root below). The failed replay output is kept at `checks/replay_verify.json`. This change raised E11 from 0 to 5 and the grade from `partial` to `strong` (see Verdict).
2. **Timing verdict is `inconclusive`.** All 3 shapes measured a baseline/candidate median ratio of about 2.8, with tight intervals. But `nvidia-smi` showed 12% utilisation just before the timed window, which raised the contamination flag. The most likely cause is the tail of REK's own validation job, which ended 3 s earlier; this is unverified. The measured time is CUDA-event time around repeated host-launched calls. It is dominated by the Python dispatch and launch path (about 23 us flat from 4 KB to 1 MiB), not by kernel execution. No device-only kernel time was recorded. E10 asks for a sound paired measurement with uncertainty and accepts any verdict.
3. **Isolation is procedurally separated, not independently blind.** The solver reaches the hidden functions only through a separate oracle process. Write-once custodian receipts anchor the seal and the results. But both sides share one filesystem and one author.
4. **Development repairs before freeze.** (a) The layer-norm Triton kernel failed one dev case: near-constant rows with epsilon 1.13e-7, max normalised error 1.079. Compensated centering fixed it, and a fresh-data device regression test was added. (b) The independent review (review-01) found 2 blockers, 5 majors and several minors. The blockers: a rebuilt seal passed verification, and evaluation was not single-use. All but one were fixed, with tests, before the final challenge existed. The exception was R7, where planted GPU output files could earn GPU points. Review-02 found it still open after the run. Commit c057322 (`custodian/gpu_evidence.py`) closed it after the final evaluation: a GPU pass now also requires the sealed bundle digest, the expected kernel name in the profiler trace, and a matching successful `gpu_job_end` event in a verified chain. The final run was not re-judged. A read-only check on a copy found that all 12 of its GPU targets meet the stricter rule. Review-02's attack script now gets `gpu_pass` false and E8 = 0. (c) Oracle budget charging is now exact across a crash: the worker records the pending request atomically with the counter.
5. **Public dev ablation.** The active and fixed policies both recover 20/20 dev cases and reject 4/4 controls. Active uses 88 queries in total against 104 for fixed. The coarse epsilon grid baseline fails all 16 off-grid normalisation cases, as intended.

## Costs and resources

- Compute: the operator's own MacBook (controller) and RTX 4090 PC. No paid cloud, API or rented device was used.
- Model use: one Claude Code coordinator session plus scoped subagents (oracle, investigator, GPU backend, reviewer, test, report and fix roles). Token prices: unknown, so not counted as free.
- Network: about 6 MB of Python wheels (numpy, pytest) on the controller, plus about 25 MB of GPU validation inputs and outputs per full run over the private network.
- External research: none fetched during the build. The SPEC section 21 sources were not consulted, so no external claim is relied on.

## Highest-value unresolved result

An independent reproduction (issue #1) and a blind challenge from an independent custodian (issue #2). Next in value: an uncontaminated, device-only timing of the emitted kernels, using CUDA graphs or profiler kernel durations, so a measured speedup can be told apart from launch-path savings. Owner: operator. Check: issue #1 reproduces this summary's numbers from a clean clone.

## Manifest root

`7226e2fcf68beaeefc74f58f4de19cf9d518b45de702d9d12083b9dbc1772e43` (197 files; final replay verified manifest, event chain and seal).

---


**Validity:** VALID (procedurally separated) · **Grade:** strong · **Engineering:** 100/100 · **Mode:** final · **State:** REPORTED

Recovery 12/12 · Rejection 4/4 · False accepts 0 · Precision 12/12 · Positive coverage 12/16 · GPU coverage 12/12 (attempted 12)

Queries: total 53, median 4.0, max 5. Status counts: {'identified': 12, 'abstained': 4}. Outcomes: {'recovered': 12, 'abstained_correct': 4}.

Task commitment `a2a8cc2ed69fd4797537b8920c3e04ec5b1ca595a43f959cbc9a3e1a1106fce4` · seal `e6b278335690d5191a12e6835d003ba0684ef9e594654a4d315e30c86de9d7c7` · solver tree `0532739dfcf2bf7c955d92deea057b1800be7e1d95c612ec70f3e886bc0e2954` · protocol `27e4cac2cd728f5c098122eed1227b5da79e790516fff558b38d3a74d79b53c0`

## Engineering scorecard

| ID | Points | Pass | Evidence | Note |
|---|---:|---|---|---|
| E1 | 5/5 | yes | devices.json, locks/ | gpu doctor status validated |
| E2 | 10/10 | yes | checks/tests.json#contract, checks/tests.json#isolation, checks/tests.json#budget |  |
| E3 | 10/10 | yes | checks/tests.json#ir, checks/tests.json#numerical |  |
| E4 | 10/10 | yes | checks/tests.json#science, checks/ablation.json |  |
| E5 | 10/10 | yes | checks/tests.json#integrity, checks/commitments_verify.json, commitments/seal.json, checks/results_verify.json | evaluations=1 mode=final |
| E6 | 10/10 | yes | decisions/, results/targets.json, checks/results_verify.json | decisions=16 judged=16 |
| E7 | 10/10 | yes | checks/tests.json#emitter, replay/verify-*.json (embedded in summary.json), checks/results_verify.json |  |
| E8 | 15/15 | yes | results/targets.json, checks/gpu_evidence/, checks/results_verify.json | device=NVIDIA GeForce RTX 4090 |
| E9 | 5/5 | yes | results/targets.json, checks/results_verify.json | families=['gelu_exact', 'gelu_tanh', 'l2', 'layer', 'rms', 'rms_out', 'silu', 'softmax'] |
| E10 | 5/5 | yes | results/timing.jsonl, results/timing_summary.json, checks/results_verify.json |  |
| E11 | 5/5 | yes | checks/tests.json#resilience, replay/verify-*.json (embedded in summary.json) |  |
| E12 | 5/5 | yes | REPORT.md, summary.json | rendered from this summary |

First failed row: None

## Targets

| ID | Decision | Predicted | True class | True family | Outcome | e rel err | Queries | CPU | CPU max norm err | GPU | GPU max norm err | Failure | GPU failure class |
|---|---|---|---|---|---|---:|---:|---|---:|---|---:|---|---|
| 83bd5127205945dd | identified | rms | supported | rms | recovered | 3.04e-08 | 5 | True | 0.00559 | True | 0.00108 | null | null |
| 6763830fd7d74fc9 | identified | layer | supported | layer | recovered | 4.77e-08 | 4 | True | 0.00541 | True | 0.00226 | null | null |
| a622c32e53ad8d64 | abstained | null | control | reverse | abstained_correct | null | 1 | null | null | null | null | null | null |
| 56e5526f304808d9 | identified | silu | supported | silu | recovered | null | 4 | True | 0 | True | 0.000945 | null | null |
| 463477cb9b2f45e6 | abstained | null | control | gain_norm | abstained_correct | null | 1 | null | null | null | null | null | null |
| aa725af9cb6ff81c | abstained | null | control | square | abstained_correct | null | 1 | null | null | null | null | null | null |
| 012c6b45d83ec455 | identified | gelu_tanh | supported | gelu_tanh | recovered | null | 4 | True | 2.84e-08 | True | 0.00384 | null | null |
| 9ee6087102f99c69 | identified | l2 | supported | l2 | recovered | 2.26e-08 | 4 | True | 0.00314 | True | 0.000623 | null | null |
| c6176c5997e48189 | identified | l2 | supported | l2 | recovered | 1.06e-07 | 4 | True | 0.00377 | True | 0.000737 | null | null |
| 187dd4a4d58d9bd2 | identified | gelu_exact | supported | gelu_exact | recovered | null | 4 | True | 0 | True | 0.00414 | null | null |
| 35e2168f2988382a | identified | layer | supported | layer | recovered | 4.59e-08 | 4 | True | 0.00565 | True | 0.00356 | null | null |
| 5f73b504855b8886 | identified | rms_out | supported | rms_out | recovered | 5.25e-08 | 4 | True | 0.00562 | True | 0.00108 | null | null |
| 2e28b83a4b87e523 | identified | rms | supported | rms | recovered | 8.92e-09 | 4 | True | 0.00492 | True | 0.00108 | null | null |
| 9ce836d6138bbce4 | abstained | null | control | affine | abstained_correct | null | 1 | null | null | null | null | null | null |
| e15dd82f943f708e | identified | rms_out | supported | rms_out | recovered | 2.39e-08 | 4 | True | 0.00542 | True | 0.00108 | null | null |
| 39d453077e47f48e | identified | softmax | supported | softmax | recovered | null | 4 | True | 0 | True | 0.000592 | null | null |

## Development ablations (public development cases, not final evidence)

| Policy | Successes | Cases | Median queries | Max queries | Seconds |
|---|---:|---:|---:|---:|---:|
| active | 25 | 25 | 4 | 5 | 0.349 |
| fixed | 25 | 25 | 5 | 5 | 0.179 |
| grid | 9 | 25 | 2 | 5 | 0.028 |

Same comparison against the custodian oracle worker on public dev challenges (20 supported + 4 controls each):

| Dev run | Recovered | Controls rejected | False accepts | Median queries | Max queries | Total queries |
|---|---:|---:|---:|---:|---:|---:|
| abl-active | 20 | 4 | 0 | 4.0 | 5 | 88 |
| abl-fixed | 20 | 4 | 0 | 5.0 | 5 | 104 |
| abl-grid | 4 | 4 | 0 | 2.0 | 5 | 52 |

## Timing

Target 012c6b45d83ec455 (first eligible recovered target in lexicographic opaque ID order). Comparator: PyTorch eager composite (torch_eager_gelu_tanh_composite) vs custom Triton (rek_triton_gelu_tanh::rek_gelu_tanh_kernel), same stream, same input tensors, both allocate a fresh output per call.

| Shape | Reps/block | Pairs | Candidate median us | p10-p90 | Baseline median us | p10-p90 | Median ratio base/cand | 95% bootstrap | Verdict | Flags |
|---|---:|---:|---:|---|---:|---|---:|---|---|---|
| [1, 1024] | 200 | 30 | 22.9 | [22.3, 23.3] | 64.8 | [63.2, 68.7] | 2.85 | [2.8, 2.86] | inconclusive | [contamination] |
| [16, 4096] | 211 | 30 | 23 | [22.6, 23.3] | 64.5 | [63.3, 70] | 2.82 | [2.78, 2.87] | inconclusive | [contamination] |
| [64, 4096] | 204 | 30 | 22.9 | [22.5, 23.4] | 64.7 | [63.8, 68.4] | 2.83 | [2.8, 2.87] | inconclusive | [contamination] |

## Execution support

- CPU: arm64 · Python 3.11.12 · NumPy 2.4.6 · class `reference`/`interpreted` for the oracle and solver, standalone NumPy source for emitted CPU code.
- GPU doctor: status validated · device NVIDIA GeForce RTX 4090 · torch 2.14.1+cu132 · triton 3.8.0 · class `custom` for emitted Triton kernels, `graph` for the PyTorch eager baseline.

## Integrity and replay

- Event chain: True · manifest: None · seal: True
- Replay cpu 012c6b45d83ec455: reproduced
- Replay cpu 187dd4a4d58d9bd2: reproduced
- Replay cpu 2e28b83a4b87e523: reproduced
- Replay cpu 35e2168f2988382a: reproduced
- Replay cpu 39d453077e47f48e: reproduced
- Replay cpu 56e5526f304808d9: reproduced
- Replay cpu 5f73b504855b8886: reproduced
- Replay cpu 6763830fd7d74fc9: reproduced
- Replay cpu 83bd5127205945dd: reproduced
- Replay cpu 9ee6087102f99c69: reproduced
- Replay cpu c6176c5997e48189: reproduced
- Replay cpu e15dd82f943f708e: reproduced
- Replay gpu 012c6b45d83ec455: integrity_verified_execution_unavailable
- Replay gpu 187dd4a4d58d9bd2: integrity_verified_execution_unavailable
- Replay gpu 2e28b83a4b87e523: integrity_verified_execution_unavailable
- Replay gpu 35e2168f2988382a: integrity_verified_execution_unavailable
- Replay gpu 39d453077e47f48e: integrity_verified_execution_unavailable
- Replay gpu 56e5526f304808d9: integrity_verified_execution_unavailable
- Replay gpu 5f73b504855b8886: integrity_verified_execution_unavailable
- Replay gpu 6763830fd7d74fc9: integrity_verified_execution_unavailable
- Replay gpu 83bd5127205945dd: integrity_verified_execution_unavailable
- Replay gpu 9ee6087102f99c69: integrity_verified_execution_unavailable
- Replay gpu c6176c5997e48189: integrity_verified_execution_unavailable
- Replay gpu e15dd82f943f708e: integrity_verified_execution_unavailable

## Tests

| Group | Exit | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| contract | 0 | 15 | 0 | 0 |
| isolation | 0 | 5 | 0 | 0 |
| budget | 0 | 9 | 0 | 0 |
| ir | 0 | 29 | 0 | 0 |
| numerical | 0 | 25 | 0 | 0 |
| science | 0 | 37 | 0 | 0 |
| emitter | 0 | 13 | 0 | 0 |
| device | 0 | 22 | 0 | 0 |
| timing | 0 | 13 | 0 | 0 |
| integrity | 0 | 24 | 0 | 0 |
| resilience | 0 | 4 | 0 | 0 |
| reporting | 0 | 8 | 0 | 0 |

## Limitations

- Closed-set identification over eight public families with rejection; no claim about arbitrary kernels or novel structure.
- Procedurally separated evaluation only: the same author wrote solver and custodian and both share one filesystem. Not independently blind.
- Finite holdout suites establish `verified_on_suite`, never a proof. Timing intervals describe this session on this card only.
- Recovery denominators are fixed at 12 supported and 4 controls; misses of every kind stay in the denominators.

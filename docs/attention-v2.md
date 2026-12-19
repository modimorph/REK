# REK v2 track T8: black-box attention identification (16 Dec 2026)

Scope: SPEC.md section 19.2, row "Attention". Library semantics and sources: `docs/attention-research.md`.

## Family

`out[h, i] = sum_j w_ij v[g(h), j]`, `w_i = softmax_j(f(s * q[h,i] . k[g(h),j]))` over visible keys, with float32 inputs and outputs.

| Variable | Values |
|---|---|
| scale `s` | any positive float |
| softcap `f` | identity, or `c * tanh(x / c)` on the scaled logit |
| causal | none, top-left (`j <= i`), bottom-right (`j <= i + Lk - Lq`) |
| window `W` | None, or keys `last - W + 1 .. last` (causal only; `W = left + 1` in FlashAttention terms) |
| empty rows | NaN, zero, uniform mean of all values (finite large negative mask) |
| head map `g` | any table; labelled MHA, MQA, GQA grouped (`h // G`), GQA tiled (`h % Hkv`) |

The interface (`heads_q`, `heads_kv`, `head_dim`) is given; sequence lengths are free. Requires `head_dim >= 5`.

## Probes (12 to 17 calls; budget 24; repair of 16 Dec 2026 included)

```mermaid
flowchart TD
    A["mask_wide 7x13, q=0"] --> B["repeat_mask_wide: identical input"]
    B --> C["mask_tall 13x7, q=0"]
    C --> C2["mask_decode 1x13, q=0"]
    C2 --> D{"non-causal, or causal with no window cut yet?"}
    D -- yes --> E["mask_long 2xN (BR and non-causal) or Nx2 (TL), N = 8192 direct, contract-limited on the wire"]
    D -- no --> F{"window known, empty rule unseen?"}
    E --> F
    F -- yes --> G["mask_empty_row Lk=1"]
    F -- no --> H["scale_small: one-hot keys and values, |s y| small"]
    G --> H
    H --> I["softcap_sweep: logits up to about +-84, jittered off the bf16/fp16 grid, one sign per row"]
    I --> J["softcap_sweep_flip: signs flipped"]
    J --> K["verify: up to 6 calls, per-run seed; shapes 1xN, Lq>Lk with a gap of 8 or more, LxL, random; gains 1, 3, 6"]
```

- Mask probes: `q = 0` makes every visible logit equal for any scale or softcap, so weights are uniform on the visible set. Value columns hold 1, x, x^2, x^3 of the key position and a random code per kv head. Column 0 tests normalisation (sum = 1). The moments test one contiguous range per row. The codes read the head map and reject value mixing. Empty rows show as NaN, zero or the full-range mean.
- The mask fit is hypothesis-driven: every (causal kind, window) hypothesis predicts each row's range; window candidates come from the observed range centres. Unequal lengths (7x13, 13x7) separate top-left from bottom-right.
- Scale probes: `Lq = Lk = n <= head_dim`, keys and values one-hot, so `q[h,i,j] = y_ij` sets each logit and `log(w_ij / w_ii)` reads `f(s * y_ij)` directly. The fit chooses linear vs tanh-cap by max error in units of `1e-5 (1 + |t|)`. A linear fit also reports the smallest cap still consistent.
- Verification: up to 6 calls. The seed is drawn per run and recorded with the shapes and gains in `classes["verify"]` (wire: `<target>.evidence.json`). Shapes always include a decode shape (Lq = 1), Lq > Lk with a gap of at least 8, the longest square the element and work budgets allow, and random shapes. The output is compared with the emitted kernel run in float64. Tolerance: `|delta| / (1 + |pred|) <= 1e-4 * (1 + 0.04 * max|logit| of the row)`. That is absolute below 1, and it is widened for large logits to allow float32 rounding. The NaN pattern must match exactly. The check is a sample, not a proof: behaviour that changes only on shapes outside the probes and the sample can still pass.
- Wire path only: 2 extra cross-shape calls at another head count (group size 3 or more) and at a head dimension below 9 and above 16. They check the shape-generic module.
- Status: `identified` (every variable single-valued; a softcap bound counts as resolved), `equivalence` (a variable is unobservable in the family, or a window is only bounded below by the longest probe and the bound is under the contract length or no contract length was given), `abstain` (reason + counterexample). On the wire, a window class inside the contract length is recorded as `abstained` with reason `ambiguous`, never as `window=None` identified.

## Dev results (`PYTHONPATH=src python -m rek.attn.dev`)

| Target | Kind | Status | Queries | Result |
|---|---|---|---|---|
| mha_plain | pos | equivalence | 9 | all variables right; class on empty_rows; bound on softcap |
| sdpa_causal_topleft | pos | equivalence | 10 | all variables right; class on empty_rows; bound on window, softcap |
| flash_causal_bottomright | pos | identified | 10 | all variables right; bound on window, softcap |
| naive_causal_bottomright_nan | pos | identified | 10 | all variables right; bound on window, softcap |
| finite_mask_uniform | pos | identified | 10 | all variables right; bound on window, softcap |
| gqa_grouped | pos | identified | 10 | all variables right; bound on window, softcap |
| gqa_tiled | pos | equivalence | 10 | all variables right; class on empty_rows; bound on window, softcap |
| mqa_custom_scale | pos | equivalence | 9 | all variables right; class on empty_rows; bound on softcap |
| custom_scale_causal | pos | equivalence | 10 | all variables right; class on empty_rows; bound on window, softcap |
| gemma_softcap50 | pos | identified | 10 | all variables right; bound on window |
| strong_softcap5 | pos | equivalence | 9 | all variables right; class on empty_rows |
| window4_bottomright | pos | identified | 9 | all variables right; bound on softcap |
| window3_topleft_softcap | pos | identified | 9 | all variables right |
| window100_bottomright | pos | identified | 10 | all variables right; bound on softcap |
| window1_diag | pos | equivalence | 6 | all variables right; class on scale, softcap |
| cap_before_scale | pos | identified | 10 | all variables right; bound on window |
| min_head_dim5 | pos | identified | 10 | all variables right; bound on window, softcap |
| neg_logit_cross_head | neg | abstain | 8 | target differs from the best in-family explanation |
| neg_symmetric_window | neg | abstain | 3 | no causal/window hypothesis explains the visible key ranges |
| neg_cross_head | neg | abstain | 1 | value-head codes not reproduced (cross-head contamination or value precision loss) |
| neg_sigmoid_norm | neg | abstain | 1 | outside the softmax family: weights sum to 3.5, not 1 |
| neg_dropout | neg | abstain | 1 | outside the softmax family: weights sum to 1.11111, not 1 |
| neg_alibi | neg | abstain | 1 | query heads disagree on the visible keys of one row |
| neg_bf16_core | neg | abstain | 1 | value-head codes not reproduced (cross-head contamination or value precision loss) |
| neg_per_head_scale | neg | abstain | 5 | query heads apply different logit transforms |
| neg_fp16_core | neg | abstain | 1 | outside the softmax family: weights sum to 0.999512, not 1 |
| neg_dilated_mask | neg | abstain | 3 | no causal/window hypothesis explains the visible key ranges |
| neg_length_scaled | neg | abstain | 8 | target differs from the best in-family explanation |

| Variable | Exact | Correct class | Denominator |
|---|---|---|---|
| scale | 16 | 1 | 17 |
| causal | 17 | 0 | 17 |
| window | 17 | 0 | 17 |
| empty_rows | 11 | 6 | 17 |
| head_map | 17 | 0 | 17 |
| softcap | 16 | 1 | 17 |

Summary: 17/17 positives with every variable right (3 identified, 14 equivalence, final commit), 17/17 emitted NumPy kernels match the float64 reference, 11/11 negatives abstain. Queries: median 14.5 and max 15 over all 28 targets; median 15, max 15 over positives.

Random family sweep (`python -m rek.attn.dev --sweep 400 --seed 23`, seed not used during development): 400/400 positives right, 400/400 emitted kernels match the reference, median 10 and max 11 queries. Per variable exact + correct class of 400: scale 391 + 9, causal 400 + 0, window 394 + 6, empty rows 204 + 196, head map 400 + 0, softcap 368 + 32. "Class" for window and softcap means a bound (`window >= 1024` for top-left, `>= 8192` for bottom-right; `softcap >= c_min`) that contains the truth.

## Real library validation (T8b, 16 Dec 2026, RTX 4090)

Versions: torch 2.14.1+cu132, triton 3.8.0, numpy 2.5.4, Python 3.13.16, CUDA 13.2. flash-attn is not installed there and was not installed. Identifier ran on the PC (`python -m rek.attn.real_libs_remote real`), head_dim 16, budget 24. Library semantics per `docs/attention-research.md`; the empty-row rule is unspecified for `is_causal` and is reported as observed.

| Config group | Configs | Result | Queries |
|---|---|---|---|
| plain, `is_causal`, custom scale 0.3 (math, efficient, auto; float32) | 12 | 12/12 agree; causal = top-left; scale right; empty rows unobservable (class) | 9-10 |
| explicit bool mask, top-left (math, efficient) | 2 | 2/2 agree | 10 |
| explicit bool mask, bottom-right (math, efficient, GQA 8x1 math) | 3 | 3/3 agree; fully masked rows read as zero | 10 |
| `enable_gqa=True`, 8 q heads over 2 kv heads (causal math, efficient, auto; plain math) | 4 | 4/4 agree; head map grouped | 9-10 |
| float16 / bfloat16 inputs (flash, efficient, math, auto) | 7 | 7/7 abstain (reduced-precision core); flash `is_causal` with Lq != Lk raises, abstain after 1 query | 1-6 |
| cuDNN backend, float32 | 1 | unavailable ("No available kernel"), not counted | n/a |

Totals: 18/18 available float32 configs agree on scale, causal, window, head map, softcap (denominator 18 per variable); 0 disagree; 7/7 reduced-precision cores abstain; 1 backend unavailable. No window or softcap was reported where the library has none. Findings: (1) PyTorch `is_causal` is top-left for Lq != Lk on the math and efficient backends, as documented. (2) A bool mask with fully masked rows returns zero on the math and efficient backends of torch 2.14.1, not NaN. (3) The flash backend refuses `is_causal` with Lq != Lk, so it abstains by refusal. Device tests (`python -m rek.attn.device_tests`): 3/3 source parses, 3/3 Triton kernels match the float64 reference on the 4090; no emitter bug found. Raw JSON stayed in the git-ignored `runs/t8b/`.

## Tests

- `tests/attn/test_attn_reference.py`: reference against the FlashAttention README matrix, PyTorch `tril`, window, empty-row rules, head maps, softcap.
- `tests/attn/test_attn_counterexamples.py`: alignment separated only by unequal lengths; each empty-row rule; empty-row class when no row can be empty; cross-head contamination (value and logit level) rejected; scale vs softcap distinguished; window 1 gives an unobservable scale; out-of-family negatives abstain; budget; long-probe fallback.
- `tests/attn/test_attn_emit_and_dev.py`: emitted module written to disk, imported standalone, matched to the reference; dev set; 30-member sweep.
- `tests/attn/test_attn_emit_triton.py`: Triton source parses on CPU; the device comparison skips without torch, triton and CUDA.

## Repair after the independent review (16 Dec 2026, branch v2-t8-repair)

The review (`/tmp/rek-review-v2-attn.md`, of frozen 017d8d7) found 14 of 19 adversarial black boxes falsely accepted. The numbers below rerun the reviewer's own scripts. These are known adversaries, not fresh ones: the repair was written while looking at them.

| Check | Before (017d8d7) | After |
|---|---|---|
| Direct adversaries `r1_direct_adversaries.py`, false accepts | 8/13 | 0/13 (10 abstain; 3 accepted and correct on held-out) |
| Direct controls wrong on held-out | 0/3 | 0/3 |
| Wire adversaries `r4_wire_adversaries.py`, false accepts | 6/6 | 0/6 in 4 runs (W1 now identified as window=100 with 0/114 held-out failures) |
| Wire controls wrong on held-out | 0/3 | 0/3 |
| Wire faults `r5_wire_robustness.py` (10 fault modes x 2 positions, plus a clean run) | 4 hang, 3 crash `solve_all`, 4 accept corrupt or mismatched replies | 0 hang, 0 crash; every fault ends as `abstained` with a reason (`timeout`, `invalid_response`, `budget_exhausted`) |

The fake contract in r4 and r5 used the reviewer's interpreter path, so the r5 driver was copied to `/tmp/t8r_repro/r5_local.py` with the interpreter path quoted. The scripts were not otherwise changed.

Changes:
- Probes: an Lq = 1 decode probe, and a long probe for non-causal fits. The top-left long probe is now N x 2 (row i sees key j only if the window reaches i - j), so it reaches the contract length within the work budget. The softcap sweep is jittered off the bf16/fp16 grid. Verification is per-run random (see Probes).
- A window that is only bounded below by the longest probe, with the bound under the contract length, is an equivalence class. The wire records it as `abstained` (`ambiguous`), never as `window=None` identified.
- Wire client: per-read timeout (20 s default), a reply size limit, request_id, rev, sha256, dtype, shape and byte-count checks, and per-target isolation with a worker restart after a desync. Pred records keep exactly 5 keys; evidence (verify seed and shapes, window class, fault category) goes to `<target>.evidence.json`. `queries_used` counts every query sent.
- Regression tests: `tests/attn/test_attn_repair.py`, 21 cases. 13 of 17 fail on 017d8d7; the 4 timeout cases were not run there because they hang. The remaining 4 pass there and stay as coverage.
- Dev set after the repair: 17/17 positives right, 17/17 kernels, 11/11 negatives abstain. Queries: median 13.5, max 14. Status: 3 identified, 14 equivalence, because a window bounded only by the probe now counts as equivalence when no contract length is given. Sweep of 400 (seed 23): 400/400 right, 400/400 kernels, max 14 queries; window exact 400/400.

## Probed envelope and inherent limits (second repair, 16 Dec 2026)

A fresh-adversary check of 4d49c5f passed 5 of 11 new adversaries: 1 on direct calls, 4 on the wire. Two changes follow.

- Wire head grouping: the identifier sees only heads 6/3 (G = 2). The shape-generic module could therefore pick the wrong grouping at larger G. Two extra wire queries now confirm the mapping: zero q and k, one-hot values per kv head, at heads `(H, 2)` and `(H, H/2)` with H = the contract's maximum even head count (16/2 is G = 8; 16/8 is G = 2). A mismatch abstains. Regression test: `test_wire_grouping_that_switches_at_large_group_size_is_rejected`. It fails on 4d49c5f.
- Every identification records a per-property envelope: `classes["envelope"]` on direct calls, `envelope` in `<target>.evidence.json` on the wire. A property is claimed only inside its own probe range:
  - `mask_window`: max Lq and Lk of the q = 0 mask probes. These probes cannot see scale, so they do not extend the scale claim.
  - `scale`: max Lq and Lk of the probes that measure the logit transform: the scale probes, `logit_top` and the random verification. On the wire, two cross-shape calls add other head counts and head dimensions.
  - `precision_clamp`: the largest |logit| reached by a deterministic probe (softcap sweep up to about 84, `logit_top` up to 240).
  - `verify_sampled_max_abs_logit` is informational only: random rows reach it, so it carries no claim.
- Third repair (98e14ca): the probe `logit_top` is deterministic, seed-independent and costs one query. Each row puts two keys at logits between 120 and 240, separated by a non-dyadic gap (0.71 to 3.61). The log weight ratio must equal `f(a) - f(b)` within `2e-3 + 4e-6 |logit|`. A clamp below the top, or bf16/fp16 rounding of large logits, abstains. Tests run seeds 1, 2 and 3 for a clamp at 150 and bf16 rounding above 100. A review found that clamp and precision effects at |logit| <= 137.8 slipped through on some seeds at d7ad13c.
- Example on the test contract now (non-causal plain target): mask_window Lk 128, scale Lk 81 and Lq 72, precision_clamp |logit| 241 (deterministic), sampled verify |logit| 167 (no claim), heads checked 16/2 and 16/8, 20 of 24 queries. At cfaf90d the single envelope claimed Lk 128 and |logit| 178 for every property, which overstated scale and precision.

Inherent limits under the 24-query and element budgets. These are not bugs:
- A scale or rule that changes only at lengths beyond `scale.max_lk` cannot be seen. On direct calls, scale is measured up to Lk 512 at most, while the mask is probed up to 8192. On the wire, both are bounded by the contract and the element budget.
- Clamps, saturation or reduced-precision rounding that start only above `precision_clamp.max_abs_logit` (240 when `logit_top` runs) cannot be seen. A target with a softcap c never produces logits above c, so for it the claim is effectively up to c. When no row has two non-diagonal visible keys (window 1 or 2), `logit_top` is skipped and the envelope shrinks to the softcap sweep.
- The claim stops at the envelope. Outside it, the prediction is an extrapolation of the family's formula.

## Files

`src/rek/attn/`: `spec.py`, `reference.py` (float64 scalar loops), `targets.py` (dev targets), `identify.py`, `emit_numpy.py`, `emit_triton.py`, `dev.py`, `wire.py` (rek.proto/2 client and `attn-solve`), `real_libs.py`, `real_libs_remote.py`, `device_tests.py`. Tests also include `tests/attn/test_attn_wire.py`, `test_attn_real_libs.py`, `test_attn_repair.py` (review regressions), `fake_attn_worker.py` and `faulty_attn_worker.py`.

## Limitations

- Dev targets and the identifier have the same author. The sweep reuses the dev targets' library code. Real PyTorch SDPA was run on the 4090 (see the T8b section); FlashAttention was not (not installed). The independent challenge set (T1) is the real test.
- The Triton emitter ran on the 4090 for 3 specs (T8b); other specs are untested on device.
- Out of family. These abstain only when the effect is above the detection size on the probed and sampled shapes: non-causal or asymmetric windows, ALiBi and other position biases, explicit `attn_mask` inputs, dropout, reduced-precision cores, per-head scales. Before the repair, the review found ALiBi slope 4e-7, bf16 rounding of logits above 30 or 100, and a per-head scale of 3e-5 accepted. The first three now abstain on those known repros. The per-head 3e-5 case is within tolerance and harmless. float16 and bfloat16 inputs are not supported.
- Windows longer than the long probe are reported as a bound, not a value. The long probe reaches 8192 on direct calls; on the wire it is limited by the contract (`min(length max, max_work / (2 * heads_q * (d + dv)))`, 128 for the test contract). Softcaps above about 1e4 at float32 are reported as a bound.
- Verification is a sample of up to 6 random calls. A target that differs only on shapes outside the probes and the sample can pass. The counterexample search is not exhaustive. The review adversaries used for the before/after numbers are known adversaries, not fresh ones.
- `head_dim < 5` abstains: the mask probe needs four moment columns and a head code.

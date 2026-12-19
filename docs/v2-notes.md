# REK v2 discovery expansion (track T4): design, results, limits

Branch `v2-t4-discovery`. Research sources: `docs/research-v2.md`. All numbers below come from runs on the MacBook (CPU only) on 16 Dec 2026.

## Flow

```mermaid
flowchart TD
    D["describe: inputs, outputs"] --> P["fixed probes: 3 structure (w 5, 8, 13), repeat, row subset+permutation, eps scales 1e-5..1, zero/constant rows"]
    P --> G{"repeat equal? rows independent?"}
    G -- no --> A1["abstain: nondeterministic / cross_row_dependence + counterexample"]
    G -- yes --> R["residual output: match x+r, x, r, x-r, r-x"]
    R --> E["staged enumeration up to 3 stages, OE pruning on structure probes, overflow stress mask"]
    E --> S["loose screen with epilogues: plain, w, 1+w, b, alpha, beta, alpha*v+beta, u(alpha*v[+beta]), x*u(alpha*v)"]
    S --> F["strict fit on all observations: eps (log grid + ternary), alpha/beta (inverse LS + polish)"]
    F -- none pass --> A2["abstain: no_in_grammar_fit + closest candidate"]
    F --> C["equivalence classes on a local probe pool"]
    C -- several --> Q["active probe: max separated pairs, query, refit"] --> C
    C -- one --> K["3 confirmation probes (w 97, w 1021 mixed scale, near-constant/zero/tiny rows)"]
    K -- fail --> A3["abstain: confirmation_failed + counterexample"]
    K -- pass --> I["identified: IR v2 + CPU module + rek.pred/2"]
```

## Modules (all new, `src/rek/v2/`)

| File | Role |
|---|---|
| `ir.py` | `rek.ir/2` typed hash-consed DAG; kinds mat/col/vec/scalar; shape inference; canonical text; JSON round trip; float64 evaluator |
| `search.py` | stages, enumerator, epilogues, fitting, graph builder |
| `solve.py` | probe plan, solver loop, `rek.pred/2` writer, `solve_all` |
| `proto.py` | `rek.proto/2` framing and client |
| `dev_oracle.py` | public dev oracle (REK-authored targets, scalar `math` code, no IR import) |
| `emit_cpu.py` | standalone NumPy module, float64 compute, float32 cast, `run(**inputs)` |
| `emit_triton.py` | one program per row, masked reductions, NaN-prefilled outputs |
| `stress.py` | random in-grammar targets, in-process oracle, holdout-style check |

CLI: `python -m rek v2-solve --worker-cmd "<cmd>" --out <dir> [--worker-cwd <dir>] [--targets a,b]`. Predictions are `<dir>/<target_id>.json` plus `<target_id>.py`. Evidence goes to `<dir>-evidence/` so the prediction folder holds only judged files.

## Decisions (one line each)

- Canonicalization: sort operands of `add`/`mul` only, drop `x*1`, `x/1`, `neg(neg(x))`, fold constants in float64; never flatten associativity or rewrite `sqrt(square(x))` (Herbie: real identities fail in floats).
- Search: staged chains with OE pruning (TRANSIT/EUSolver), not egg or PySR: bounded, deterministic, can support abstention; PySR needs Julia and cannot prove absence.
- Eps: signatures use witness eps 1e-3 so inside/outside placement stays distinct; screening uses eps 1e-9; strict fit uses tiny-magnitude probes (research: eps placement only shows at |x| ~ 1e-4).
- Weight forms `w` and `1 + w` are both epilogues (Gemma, Liger offset, TE zero_centered_gamma).
- Residual output = post-add sum, matched separately (vLLM, Liger return `x + r`).
- Inner constants: fitted by inverting a top-level invertible unary (tanh, sigmoid, erf, exp) and solving least squares, then polishing in output space.
- Equivalence: survivors that agree on every pool probe form one class; the representative is the smallest op count; the class is in evidence.
- Overflow: an extra 600-900 magnitude stress probe is part of each signature, so `exp(x)/sum(exp(x))` and the max-shifted softmax stay separate and the active loop picks the stable one.

## Grammar counting conflict

The brief and plan say depth <= 6, <= 12 nodes. Fused residual weighted RMSNorm with bias has depth 8 under leaf = 0 counting. T1's PREREG says all supported targets are depth <= 6. The solver therefore accepts depth up to 10 (`SOLVER_MAX_DEPTH`) and never rejects a fitting expression for depth; `ir.MAX_DEPTH = 6` stays the public constant.

Review F4, lead ruling (16 Dec): no code change. The solver searches a superset of the public grammar; scoring is numerical. Two differences from PREREG counting are disclosed here:
- Depth: the solver accepts depth <= 10 (leaf = 0). Examples: layernorm without w, b is depth 7; fused add RMSNorm with w, b is depth 8; gelu_tanh(x) is depth 8.
- Nodes: the solver's 12-node cap counts operations only; PREREG counts operations plus constants. gelu_tanh(x) has 13 under PREREG counting. Fitted constants (eps, alpha, beta, gamma, LM parameters) are never counted by the solver.
- So the solver can identify an expression that PREREG calls out of grammar. That is a numerical match, not a grammar claim.

## Repair phase (v2-t4-repair, from 4a62343)

| Review finding | Fix | Regression test |
|---|---|---|
| F1 crash on deep fitted graph | survivors must pass `IR.validate` as a final graph; per-target catch-all to `internal_error`; `solve_all` always writes every target and `summary.json` | `test_robustness.py::test_internal_error_becomes_abstention`, dev target `edge-gelu-tanh-res-wb` |
| F2 protocol faults | describe inside the per-target guard; 30 s read deadline (`select`); worker restart (at most 3) and replay with the same request id | `test_robustness.py::test_protocol_fault_isolated_to_one_target[describe_reject,crash,hang]` |
| F3 narrow confirmation | 5 confirmation probes from a per-run `os.urandom` seed (recorded as `confirm_seed`): 4x97, 8x1 (scales 1e-6..1e3), 5x1500 near-constant (3+1e-5, 100+1e-3, constant, zero), 2x4096, 4x2048 at |x| up to 1000 (clipped 4000); 24 280 x elements, 64 044 with x, r, w, b; whole plan about 71 600 of 131 072 | dev negatives `neg-clamp30-w`, `neg-block1024-rms-w`; `test_confirmation_plan_is_seeded_wide_and_large` |
| F5 self-grading | `scalar_ref.py` (pure Python `math`, row by row) answers stress queries (24-query, 131072-element budget, nonfinite rejected) and grades the emitted CPU module, widths to 4093, |x| to 300 sigma | IR vs scalar_ref max relative diff 6.1e-14 over 60 random targets |
| F6 nonfinite compare | `norm_err` returns inf on +inf vs -inf and NaN vs inf | `test_norm_err_distinguishes_nonfinite_kinds` |
| F7 eps range | grid 10^-14..10^-0.3; eps candidates screened on rows with mean(x^2) >= 2; `eps_interval` by bisection on the observation fit | dev targets `dev-rms-big-eps` (0.2), `dev-rms-tiny-eps` (1e-12); interval must contain the true eps |
| F9 snapping | alpha, beta, gamma snap to half-integers only if the observation score does not worsen; confirmation failure reverts the snap and re-checks all confirmation probes | none (untested path) |

Fresh-seed stress (seeds never run before the repair; 30 targets each; independent scalar grader for both columns; 4 runs in parallel on the shared MacBook, CPU only):

| Seed | 4a62343 | 3fbbab0 | Wrong (both) |
|---|---:|---:|---:|
| 20000 | 13/30 | 15/30 | 0 |
| 30000 | 20/30 | 23/30 | 0 |
| 50000 (never inspected) | 15/30 | 20/30 | 0 |

The float32 confirmation fix (3fbbab0) came from two losses seen on seed 30000 (exact `exp` targets rejected at |x| = 1000). Seed 50000 was not looked at before its run. Solver seconds under that load (3fbbab0, 90 targets): median 10-20, max 34.8; the LM fallback starts only before 36 s and stops at 42 s.

New search features: `lin2` epilogue (alpha*V + gamma*basis + beta, basis in x, x^2, |x|, r, x+r, w*x, w, b), exact weighted affine fit, and `param.py`, a Levenberg-Marquardt fallback for inner constants (u(p0*base+p1), u((base+p1*base^3)*p0), outer affine) that runs only when nothing else fits and elapsed < 36 s.

## Probed envelope (post-batch-B change, not held-out evaluated)

Batch B was judged on 3db8bcf. The commit after it adds two confirmation probes and records the probed envelope. It was not evaluated on any held-out batch.
- Each prediction's evidence holds `probed_envelope`: widths probed, max width, max non-power-of-two width, max |x|, and the count of outlier rows (row max |x| >= 1000 and >= 1000 x row median |x|).
- Plan after this change: max width 4096; max non-power-of-two width 4093 (3 rows); max |x| 4096 (the oracle bound; |x| = 1e4 cannot be sent); outlier rows: single spikes at 3000-4096 inside unit-scale rows, and one row of |x| in [2900, 4096].
- Worst-case elements with x, r, w, b: 119 706 of 131 072. Queries: 7 reserved for confirmation.
- Claims stop at this envelope. A target that differs only at widths over 4096, at |x| over 4096, or on input patterns not probed (for example a reduction that drops columns at a width not probed) can still be accepted wrongly. The fresh re-review of 3db8bcf found 3/11 such near-grammar false accepts.

## Results (CPU)

- Full suite at b072dc5: 343 passed, 30 skipped (v1 270 passed + 22 skips, unchanged; v2 73 passed + 8 device skips). After 26816e0: v2 Triton and protocol files 16 passed, 8 skipped.
- Own dev oracle via CLI (`tests/v2/test_solve_dev.py`): 15/15 positives identified, 7/7 negatives abstained, eps within 1 % for all 7 eps targets, all CPU modules pass `compare(..., "cpu")` against scalar references at widths 1, 7, 129, 4096.
- T1 public dev batch (custodian worker, one run, 58 queries total): 5/5 supported identified, 2/2 negatives abstained. My check of the 5 modules against `dev_reveal.json` specs (my IR evaluator as reference, not the custodian judge): max normalized error 0.0006 at the PREREG tolerance.
- Random in-grammar stress (`python -m rek.v2.stress`): see the table below.

| Seed | Code | Recovered | Wrong | Missed | Median s | Max s | Max queries |
|---|---|---:|---:|---:|---:|---:|---:|
| 1000 | 7495e04..2aec248 (before affine epilogues) | 11/30 | 0 | 19 | n/a | n/a | n/a |
| 1000 | d98511c (tuned on this seed) | 18/30 | 0 | 12 | 8.9 | 16.3 | 11 |
| 5000 | d98511c | 13/30 | 0 | 17 | 8.1 | 15.1 | 11 |
| 9000 | b072dc5 (fresh seed, not tuned on) | 13/30 | 0 | 17 | 8.6 | 39.3 (CPU shared with a test run) | 11 |

Files: `runs/v2-stress-{1000,5000,9000}.json` (untracked, `runs/` is ignored). Wrong = identified but fails a 6-width x 3-scale holdout at the PREREG tolerance. Missed are all `no_in_grammar_fit` abstentions: inner additive constants (`tanh(x + c)`, `(x + c) / max(x + c)`), two-branch DAGs, subtracted bias.

## Triton fix after the 4090 run (lead report, 16 Dec)

- Device run at b072dc5 (by another agent): 7/8 kernels passed; `dev-layernorm-wb` failed 14/70 on near-constant and exact-constant rows.
- Fix in 26816e0: every `sub(a, mean(a))` node is emitted as compensated centering (`r = a - mean`, then `r - sum(r)/n`), the v1 fix.
- CPU float32 emulation of the kernel on the three saved repro inputs (numpy, not the GPU): near-constant 64x4093 max normalized error 6.95 -> 0.001, 3x7 2.47 -> 0.0; exact-constant 0.0 both ways. Device re-run still needed.
- Device tests now include near-constant (3 + 1e-5 noise) and exact-constant rows at widths 7, 509, 4093.
- Future work (timing track): flat 512-element, 8-warp tiling for purely elementwise expressions.


## Triton path: what the GPU needs

- `REK_GPU`-free tests already check determinism, syntax and masked reductions. Device tests in `tests/v2/test_emit_triton2.py` skip without torch + triton + CUDA.
- On the RTX 4090 after the lease: install torch and triton in the PC env, run `python -m pytest -q tests/v2/test_emit_triton2.py` (8 targets x 4 shapes, tolerance `gpu`), then record kernel name from the profiler as v1 did.
- Not run yet: no GPU lease during T4.

## Limits

- One free constant per expression part: eps OR alpha/beta. Constants deep inside a non-invertible context (for example `softmax(c * x)`, `x * tanh(c * x)`) are not fitted; such targets abstain.
- The stage library is a bounded chain grammar (3 stages + epilogue), not full DAG enumeration; two-branch compositions such as `sigmoid(x) - mean(sigmoid(x)) + x` are missed (abstain, not wrong).
- Solver wall time is 3-17 s per target on this Mac; the 4-input case is near 15 s. Enumeration stops at 22 s and is marked truncated.
- Dev references for the random stress share the IR evaluator with the solver; that run measures search coverage, not reference independence.

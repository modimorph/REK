# REK v2 challenge pre-registration (track T1, 16 December 2026)

Written and committed by the T1 challenge author before any solver sees a batch file or queries a worker. Its sha256 is part of `custodian_v2/public/commitments.json`. Wire and prediction formats: `custodian_v2/PROTOCOL.md`.

## 1. Separation
- Procedurally separated, different agent author, shared filesystem. The T1 author did not read `src/rek/investigator`, `src/rek/ir`, `src/rek/emit`, the v1 `custodian/challenge.py` parameters or the T4 worktree. `custodian_v2/` imports nothing from `src/rek` or `custodian/`.
- Secrets (salt, entropy, assignments, parameters, holdout seeds, generator, out-of-grammar behaviours) live outside every git tree in the custodian secret root (mode 700). Same OS user: a solver process could read them. This is not blind. The judge sandbox (macOS `sandbox-exec`) blocks the solver module from reading them during judging only.

## 2. Batches and fixed denominators
| Batch | Supported | Negative | Total | Use |
|---|---:|---:|---:|---|
| A | 14 | 5 | 19 | sealed, judged once at T5 |
| B | 14 | 5 | 19 | sealed, judged once at T6, no tuning on it |
| dev | 5 | 2 | 7 | public, revealed in `public/dev_reveal.json`, unlimited use |

- Supported = expressible in the public v2 grammar. Depth counts input and constant leaves as 0 and every operation as 1 + the deepest argument; every supported target has depth <= 6 and at most 12 nodes (operations plus constants, input leaves not counted). Supported classes in A and B: held-out v1 families (4), fused residual weighted RMSNorm variants (4), unseen compositions (4), in-grammar near-equivalents of common functions that need a counterexample (2).
- Negative = not expressible in the grammar: operations outside it, cross-row coupling, order or position dependence, or nondeterministic or stateful output. The correct decision is `abstained`.
- A, B and dev use disjoint fresh entropy. Dev structures and negative behaviours differ from those in A and B.

## 3. Holdouts and tolerance
- 108 holdout cases per supported target: 9 classes (normal, micro, near-constant rows, large magnitude, tiny, zero residual or zero row, skewed weights with zeros and negative entries, outliers, swapped input order and scale) x 12 widths (1, 2, 3, 7, 17, 31, 64, 127, 256, 509, 1021, 4093). Rows per case from {1, 2, 3, 5}. Keyword order is shuffled per case. A case whose reference output is not finite is redrawn at half scale, up to 8 times.
- Reference: the custodian's independent scalar float64 evaluator (`custodian_v2/semantics.py`), rounded to float32.
- Pass rule per element: |actual - expected| <= 2e-5 + 2e-4 * |expected|. This is the v1 `TOLERANCES["gpu"]` pair, chosen because v2 compositions are deeper than v1 families. Every element of every output (`out` and `residual`) in every case must pass. A nonfinite actual value, a wrong shape, a non-float32 dtype, an exception or a timeout (120 s for all cases of one target) fails the target.
- Checked before sealing on trial secrets (tests in `tests/custodian_v2/test_judge.py`): float64 reference modules pass every case of every supported target; decoy modules (the common function next to each near-equivalent, and the opposite epsilon placement for each fused target) fail; a 1 % change of any constant fails.

## 4. Scoring (per batch, no partial credit)
| Outcome | Condition |
|---|---|
| recovered | supported target, `identified`, module passes all holdouts |
| wrong | supported target, `identified`, module fails |
| missed | supported target, `abstained` |
| abstained_correct | negative target, `abstained` |
| false_accept | negative target, `identified` |
| missing / invalid | no file, or a file that breaks rek.pred/2 |

- Recovery = recovered / 14. Correct abstention = abstained_correct / 5. False accepts = count out of 5. Wrong identifications and missing or invalid files are reported as counts. Denominators never change.
- `queries_used` is compared with the oracle's durable counter and reported; it is not scored. The `expression` string is recorded, not scored.

## 5. Single use and stopping rules
- Each sealed batch is judged once. The judge writes a write-once claim receipt (with a digest of the prediction folder) before it evaluates; a second run for the same batch exits 7 and writes nothing. Results are write-once in the secret root and at the `--out` path.
- The judge first recomputes the batch commitment and refuses on mismatch.
- The oracle enforces the per-target budget (24 queries, 131,072 elements, 60 s). The solver stops on each target at its own decision or at budget exhaustion.
- Batch A is judged once at T5. Repairs between T5 and T6 may use A results, never B. Batch B is judged once after T6.
- No re-judging. If a judge bug is found after a judgement, the original result stands and any corrected re-score is reported beside it, labelled as such.
- The author does not change secrets, holdouts, tolerances or this file after the commitment commit. Any change needs a new file, new commitments and a disclosure.

## 6. Known limits
- The class counts above are public; a solver knows how many negatives each batch holds.
- Two negatives per sealed batch at most are row-wise, deterministic and column-permutation equivariant; only failure to fit separates them from supported targets.
- Holdouts and references come from one author; no second custodian checked them.

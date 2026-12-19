# REK v2 amendment 3 (16 December 2026, round-3 review of b868eca)

Code-only changes. No batch secret, holdout, tolerance, batch commitment or oracle state changed.

## Queries already run on b868eca
- At 09:06 UTC the secret root held oracle state for batches A, C and attn_dev. The solver runs its worker from the separate checkout `/tmp/rek-t5-cust` (seen at 09:07 UTC: `--batch A`). Those queries ran on custodian code b868eca (code commitment 3). Batch C was judged once at 09:07:19 UTC under code commitment 3 (claim and write-once result in the secret root, `judge_error` false); this amendment does not re-judge it. Query semantics, budgets and replies are identical under this amendment; only the response-time floor's wake-up precision changes.

## Changes
| Finding | Cause found | Change |
|---|---|---|
| Batch C timing test failed 2 of 8 runs | `time.sleep` woke 1 to 10 ms late (timer coalescing) at random; with 5 negatives the medians differed by chance. Measured overshoot per target before: 1.2 to 10.1 ms medians; after: 0.06 to 0.11 ms medians (throwaway root, C shape 4x2 heads, 16x16, d=dv=16, floor 85.5 ms). Compute stays below the floor: worst negative 30 to 48 ms at that shape. | The worker sleeps until 25 ms before the floor and spins the rest. Floors unchanged. Timing tests take one measurement (no best-of-N) and passed 8 of 8 runs at load averages 46 to 138. |
| Dead judge leaves child and `cases.bin` | Children run in their own session. | Sealed judgements log each child's workdir and (PID, start time) to `receipts/judge-<batch>.children.jsonl`. Dead-claim recovery kills matching live process groups and removes `rekv2judge-*` workdirs under the temp dir; counts go into the `judge_error` result. |
| Reused PID looks alive | Claim held the PID only. | The claim records the judge's process start time (`ps -o lstart`); a PID whose start time differs counts as dead. |

The code commitment is refreshed in `custodian_v2/public/code_commitment_4.json`; files 1 to 3 are kept and superseded.

# REK v2 amendment 4 (16 December 2026): judge interpreter resolution

Code-only change. No batch secret, holdout, tolerance, batch commitment, oracle state or receipt changed.

## Status before this change
- Batch B has not been queried: at 09:30 UTC the secret root holds no oracle state and no judge receipt for B.
- Batches A and C were judged once each on the code of b868eca. Both claims record code commitment 3 (`fa6d31ba…`): C at 09:07:19 UTC, A at 09:09:44 UTC. Code commitment 2 (`4cbdf474…`) was the A/B/dev code that commitment 3 carried forward. Those judgements stand and are not repeated.

## Change
- The judge no longer carries a built-in interpreter path. It takes `--python`, else the environment variable `REK_JUDGE_PYTHON`, else its own `sys.executable`.
- The interpreter canary still runs before any claim: the chosen interpreter must import numpy and pass a known case, or the judge exits with the preflight code and burns nothing.
- The claim and the result record the interpreter source (`flag`, `env` or `judge_process`), the sha256 of its absolute path and the numpy version. They no longer record the path itself.
- The judging rules, sandbox, tolerances and scoring are unchanged.

The code commitment is refreshed in `custodian_v2/public/code_commitment_5.json`. Files 1 to 4 are kept and superseded.

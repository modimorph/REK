# REK v2 amendment 1b (16 December 2026, before any A or B judgement)

Round-2 review of 29152c6 (independent agent). No batch secret, holdout, tolerance or batch commitment changed. No A or B claim or result existed.

| Finding | Change |
|---|---|
| H3-r2 module kills the judge after the claim | Sandbox denies sending signals except to the module's own process. The claim records the judge PID. A later run that finds a claim, no result and a dead PID writes a write-once `judge_error` result (`judge_died_after_claim`) and exits 7: never a second judgement. A live PID means "in progress" (exit 7). |
| M-new-1 stream cap applied after buffering | The parent reads the pipe in 1 MiB chunks and kills the child's process group at 64 MiB (`stream_cap`). Largest honest stream is about 18 MB. |
| M-new-2 RecursionError on deep JSON | Frame headers deeper than 8 levels are rejected before parsing; any parse error, and any exception per target, is a classified target failure. |
| L-new-2 checkout under /tmp | The sandbox re-allows reading `judge_child.py` itself. |
| M4-r2 hints in history | Disclosed: commit 149e733 (`tests/custodian_v2/test_leak.py`, `custodian_v2/NOTES.md`) names family words and decoy counts, readable by any same-user solver. A and B are affected equally. History is not rewritten. |
| L-new-1 generator copies in /tmp | `/tmp/rekv2trial`, `/tmp/rekv2scratch` (mode 700) remain until the operator approves deletion. |

The code commitment is refreshed in `custodian_v2/public/code_commitment_2.json`; `code_commitment.json` is superseded and kept.

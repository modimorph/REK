# REK v2 pre-registration amendment 1 (16 December 2026, before any A or B query or judgement)

PREREG.md section 5 forbids silent changes. This file discloses the code changes made after the independent adversarial review of commit 149e733 (reviewer: a different agent; report kept outside git). No batch secret, holdout seed, holdout distribution, tolerance or batch commitment changed. The A, B and dev commitments in `custodian_v2/public/commitments.json` stay as committed in 149e733. At the time of this amendment the secret root held no A or B state, claim or result.

## What changed and why
| Finding | Change |
|---|---|
| C1 judge bypass (forged empty output records) | The child sends results over its stdout pipe after moving stdout and stderr to /dev/null; the parent requires a hello frame, exactly one record per case in order, a final done frame, and exact byte counts per output; anything else fails the target. |
| H1 element cap bypass by killing the worker | Elements are computed from the header shapes and charged with the attempt and the pending record in one durable write, before decoding; an over-cap query is never computed. |
| H2 catalog readable outside the root | Trial copy set to mode 700; sandbox denies reads of the secret root, `~/.claude`, `/private/tmp`, `/private/var/folders` outside the workdir and `tests/`; fixtures delete generator copies. Agent transcripts remain a same-user leak surface. |
| H3 single use burned without a result | Predictions folder, commitments, code commitment and an interpreter canary (numpy import, identity module) are checked before the claim (exit 3). A crash after the claim writes a write-once `judge_error` result (exit 6). Per-target errors fail that target only. |
| M1 timing side channel | Constant response floor 0.02 s + 4 us per output cell. Measured worst compute 0.9 us per cell. |
| M2 re-judging from a copied root | The code commitment records the sha256 of the secret-root path; sealed batches are judged only from that path; claims record it. A same-user copy at the same path remains possible. |
| M3 commitment scope | New committed file `custodian_v2/public/code_commitment.json`: sha256 of every custodian source, the tolerances and the root-path digest. The judge and `verify.py` refuse on any difference. |
| M4 hints in tracked files | Word list moved to the secret root; NOTES no longer states decoy counts or variant placement. |
| L1 double charge after crash | Pending requests are kept per `request_id`. |
| L2 grandchildren outlive timeout | Sandbox denies process creation; the child runs in its own process group, killed at the end. |

Scoring, denominators, holdouts and tolerance (2e-5 + 2e-4 x |expected|) are unchanged.

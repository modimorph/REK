# Review: REK v2 track T2 (origin/main..f4f067e, commits b590dc5, f4f067e)

Reviewer: independent (Opus), 2026-12-16 08:04-08:25 UTC. Read-only on the code. All attacks ran in a scratch worktree `git worktree add --detach /tmp/rek-review-t2 f4f067e` with its own venv (Python 3.11, numpy 2.4.6, pytest 9.2.0), on copies of `runs/final-20261215T214629Z` and `private/final-20261215T214629Z` placed under the scratch `runs/` and `private/`. Pristine copy: `/tmp/rek-pristine`.

## Verdict

**Changes requested.** The author's claims hold only while `manifest.json` exists and only for files inside the manifest. The manifest root, the chain head and the seal are self-anchored: nothing outside the bundle pins them, and the custodian seal receipt that does exist is never consulted. Deleting `manifest.json` downgrades every check to `PARTIAL_MANIFEST_NOT_BUILT` (exit 0), and `report` then re-anchors whatever is on disk. The v1 laundering defect (docs/reproduction-v2.md section 4 item 4, "Fixed") is still open by this path.

Tests: `python3 -m pytest -q` in the scratch copy: **309 passed, 22 skipped in 52.67 s** (matches the author's count).

## Claims checked

| Claim | Result | Evidence |
|---|---|---|
| report idempotent on intact bundle | holds | pristine copy: `report` -> `already_reported: true`, root 7226e2fc... unchanged |
| report refuses tampered bundle, exit 6 | holds only with manifest present | atkD: `report` and `report --rebuild` exit 6 MANIFEST_FILE_MODIFIED; see B1 for manifest absent |
| replay verdicts VERIFIED / PARTIAL / --strict 4 / INTEGRITY_FAILED | hold as coded | pristine VERIFIED exit 0; PARTIAL exit 0 plus stderr; tests cover --strict 4 |
| audit detects extra, missing, modified, renamed | holds for regular, non-dot, non-`.partial.`, non-`replay/` files | M3 shows planted files it ignores |
| 19 distinct codes | 19 unique strings, all emitted | SEAL_DIGEST_MISMATCH has no test; the "distinctness" test covers 4 of 19 |
| replay-failure reproduces failed CPU cases | holds on the e2e fixtures (tests pass) | it trusts unverified case files, see M2 |

## Findings

Setup for every repro (zsh, from `/tmp/rek-review-t2` = `git worktree add --detach /tmp/rek-review-t2 f4f067e`, venv with `uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -e . pytest`, bundle copies in `runs/` and `private/`, pristine copy in `/tmp/rek-pristine`):

```sh
fresh(){ rm -rf runs/$1 private/$1; cp -R /tmp/rek-pristine runs/$1; cp -R private/final-20261215T214629Z private/$1; }
```

### B1 (blocker): delete manifest.json, tamper, run report: the bundle re-anchors and verifies

Root cause: `report()` (src/rek/evaluation/pipeline.py, new block at the top) checks chain and manifest only `if (run / "manifest.json").exists()`. With no manifest it builds a fresh one over the current files. `replay` without `--strict` returns exit 0 on `PARTIAL_MANIFEST_NOT_BUILT`. The manifest root is not stored in the event chain, the custodian ledger or any handoff (grep of `7226e2fc` in events.jsonl, summary.json, REPORT.md and `private/*/receipts`: 0 hits), contrary to SPEC 14.2 "Store its digest in the final handoff".

Repro A (results tamper):
```sh
fresh atkA; R=runs/atkA
python3 -c "import json;p='$R/results/timing_summary.json';d=json.load(open(p));d['contamination']=False;json.dump(d,open(p,'w'))"
.venv/bin/python -m rek audit --run $R          # exit 6 MANIFEST_FILE_MODIFIED (correct)
rm $R/manifest.json
.venv/bin/python -m rek replay --run $R --verify  # PARTIAL_MANIFEST_NOT_BUILT, exit 0
.venv/bin/python -m rek report --run $R          # exit 0, new root c00dccb2..., points 100, grade strong
.venv/bin/python -m rek replay --run $R --verify --strict  # VERIFIED, exit 0
.venv/bin/python -m rek audit --run $R           # ok true, exit 0
```
Observed: exactly as commented; summary.json now carries `"contamination": false`.

Repro B (re-seal a changed decision; custodian receipt ignored):
```sh
fresh atkC
.venv/bin/python - <<'EOF'
import json,sys; sys.path.insert(0,'src')
from pathlib import Path
from rek.contracts import record_digest, sha256_hex, loads_strict
run=Path('runs/atkC'); d=sorted((run/'decisions').glob('*.json'))[0]
rec=loads_strict(d.read_bytes()); rec['__tampered']=True; d.write_text(json.dumps(rec,sort_keys=True))
seal=loads_strict((run/'commitments/seal.json').read_bytes())
seal['predictions'][d.stem]=sha256_hex(d.read_bytes()); seal['digest']=record_digest('rek.seal',seal)
(run/'commitments/seal.json').write_text(json.dumps(seal,sort_keys=True))
EOF
rm runs/atkC/manifest.json; .venv/bin/python -m rek report --run runs/atkC
.venv/bin/python -m rek replay --run runs/atkC --verify --strict   # VERIFIED, seal ok true, exit 0
.venv/bin/python -c "import sys;sys.path[:0]=['src','.'];from custodian import ledger;print(ledger.check_seal_receipt('private/atkC','runs/atkC'))"
# -> {'ok': False, 'problems': ['seal digest differs from receipt', 'seal file differs from receipt']}
```
The write-once seal receipt detects the re-seal, but `check_seal`, `replay`, `audit`, `report` and `replay-failure` never call it, even when `private/<run>` is present.

Fix direction: (1) report must refuse to build a manifest when one was ever built (record `manifest_built` plus root in the chain, or a custodian write-once `receipt-manifest`). (2) `check_seal` must compare with the custodian seal receipt when private data is present, and say "unanchored" when not. (3) Without an external anchor, PARTIAL must not be exit 0 once the run reached REPORTED state.

### M1 (major): score-bearing replay evidence lives outside the manifest; report embeds the latest file by name

`build_summary` awards E7 (10 pts) and E11 (5 pts) from `latest_replay(run)` = lexically last `replay/verify-*.json`. `replay/` is excluded from the manifest and from audit, so any file there is accepted, and `report --rebuild` passes the audit and embeds it.
```sh
fresh atkB; R=runs/atkB
echo '{"ok": true, "verdict": "VERIFIED", "note": "FORGED", "re_execution": [{"target": "x", "backend": "cpu", "status": "reproduced"}]}' > $R/replay/verify-99999999T999999Z-1.json
.venv/bin/python -m rek audit --run $R              # ok true
.venv/bin/python -m rek report --run $R --rebuild   # exit 0; summary.replay.note == "FORGED"; REPORT.md "Replay cpu x: reproduced"
echo '{"ok": false, "re_execution": []}' > $R/replay/verify-99999999T999999Z-2.json
.venv/bin/python -m rek report --run $R --rebuild   # points 85, grade partial (was 100 strong)
```
A stale replay taken before a tamper also stays "latest" and is embedded (repro A shows `replay_embedded: true` from the pre-tamper replay). Fix: report runs the replay itself, or embeds only a replay whose recorded manifest root and chain head equal the current ones; never pick by file name.

### M2 (major): replay-failure trusts case files without chain or manifest checks

`replay_failures` checks only the seal. It reads `results/cases_cpu/*.jsonl` directly.
```sh
fresh atkD; f=runs/atkD/results/cases_cpu/012c6b45d83ec455.jsonl; sed -i '' 1d $f
.venv/bin/python -m rek audit --run runs/atkD           # exit 6 MANIFEST_FILE_MODIFIED
.venv/bin/python -m rek replay-failure --run runs/atkD  # exit 0, status no_cpu_case_failures_recorded
```
Deleting a recorded failure line in a bundle that has failures gives the same silent `ok: true` (the v1 bundle has 0 CPU failures, so this repro edits a passing line; the code path is the same). Fix: run `audit_manifest` and `check_chain` first and refuse (exit 6) on failure; with no manifest, say so.

### M3 (major): audit ignores planted dot-files, `.partial.` files and symlinks that other commands read

`is_manifest_member` skips names starting with `.` and names containing `.partial.`; `manifest_members` skips symlinks. `pathlib.glob("*.jsonl")` still returns them.
```sh
fresh atkE; R=runs/atkE; f=$(ls $R/results/cases_cpu/*.jsonl|head -1)
head -1 $f | python3 -c "import json,sys;d=json.loads(sys.stdin.read());d['pass']=False;d['failure_class']='numeric_mismatch';print(json.dumps(d))" > $R/results/cases_cpu/.injected.jsonl
cp $R/results/cases_cpu/.injected.jsonl $R/results/cases_cpu/x.partial.jsonl
.venv/bin/python -m rek audit --run $R                     # ok true, exit 0
.venv/bin/python -m rek replay-failure --run $R            # recorded_case_failures 2 (both planted), exit 4
echo '{"x":1}' > /tmp/rek-evil.json; ln -s /tmp/rek-evil.json $R/checks/planted.json
.venv/bin/python -m rek audit --run $R                     # still ok true
.venv/bin/python -m rek replay --run $R --verify --strict  # VERIFIED (same result on atkM with only the dot-file)
```
Fix: audit reports every non-excluded path including symlinks (as `MANIFEST_FILE_EXTRA` or a new code), and the dot and `.partial.` exclusions match only the writer's own temp names.

### M4 (major): replay says VERIFIED with zero re-executions when the replay vectors are gone

```sh
cp -R /tmp/rek-pristine runs/atkI; rm runs/atkI/checks/replay_*.npz runs/atkI/manifest.json
.venv/bin/python -m rek report --run runs/atkI
.venv/bin/python -m rek replay --run runs/atkI --verify --strict   # VERIFIED, re_execution [], exit 0
```
The seal lists 12 CPU and 12 GPU artifacts (pristine replay: 24 entries); replay re-executes none and also drops the GPU `integrity_verified_execution_unavailable` entries (the GPU loop sits inside the same `if`). Fix: when the seal names a CPU artifact and `replay_inputs.npz` or `replay_<tid>.npz` is absent, emit a failure or a `NOT_REEXECUTED` verdict, never VERIFIED.

### M5 (major): report writes over a broken chain when no manifest exists

```sh
cp -R /tmp/rek-pristine runs/atkJ; rm runs/atkJ/manifest.json
python3 -c "p='runs/atkJ/events.jsonl';L=open(p,'rb').read().split(b'\n');L[10]=L[10].replace(b'\"utc\":\"2',b'\"utc\":\"3',1);open(p,'wb').write(b'\n'.join(L))"
.venv/bin/python -m rek report --run runs/atkJ   # exit 0; events 55 -> 56; new manifest over the corrupt log
.venv/bin/python -m rek replay --run runs/atkJ --verify   # INTEGRITY_FAILED CHAIN_DIGEST_MISMATCH, exit 6
```
Detection survives, but report appended evidence and froze a corrupt log into a fresh manifest (SPEC 14.3: never rewrite prior committed evidence). Fix: `check_chain` and `check_seal` before any write, manifest or not.

### m1 (minor): exit-code collision in replay-failure

`needs_private`, `replay_error`, `not_reproduced` and `class_changed` all exit 4 (`EXIT_VERIFY_FAILED`). atkK (dot-file planted, no private dir): `needs_private`, exit 4, same as a real class change. `EXIT_BACKEND_UNAVAILABLE` (3) fits the missing-data case.

### m2 (minor): malformed manifest entry crashes with a traceback (exit 1), not MANIFEST_UNREADABLE

```sh
cp -R /tmp/rek-pristine runs/atkH
python3 -c "import json;p='runs/atkH/manifest.json';m=json.load(open(p));k=sorted(m['files'])[0];m['files'][k]='zz';json.dump(m,open(p,'w'))"
.venv/bin/python -m rek audit --run runs/atkH    # exit 1, AttributeError: 'str' object has no attribute 'get'
.venv/bin/python -m rek report --run runs/atkH   # exit 1, same
```
Manifest keys with `..` would be read outside the bundle (code reading only; untested).

### m3 (minor): EVENTS_TRUNCATED for a same-length corrupt last record

atkL: replace the first `{` of the last line of events.jsonl with `[` (24217 bytes before and after): `rek audit` gives `EVENTS_TRUNCATED`. In-place corruption of the last record is mislabeled as truncation.

### m4 (minor): tests assert the precondition, not the property

- `test_report_refuses_to_launder_a_tampered_bundle` tampers only with the manifest present; no test deletes `manifest.json` first (B1).
- `test_every_corruption_kind_has_its_own_code` covers 4 of 19 codes; `SEAL_DIGEST_MISMATCH` has no test (grep over `tests/`).
- `CASES_UNREADABLE` (src/rek/evidence/failure_replay.py) is an error prefix outside the `CODES` registry.

### Not found / untested

- No exit-code collision in `replay` or `audit` beyond PARTIAL = 0 (by design, stderr warning).
- Class divergence from subset judging (`judge_cpu(case_ids=...)` runs only the failed cases, one process, one 300 s timeout): a kernel with order-dependent state would show `not_reproduced`. Untested.
- Whether the custodian helper writes `private/<run>/holdout_cache` on a cache miss (custodian/holdout.py line 88 can mkdir and savez): untested; the "read-only" docstring may be wrong on a cold cache.

## Cleanup

Scratch worktree removed with `git worktree remove --force /tmp/rek-review-t2`; `/tmp/rek-pristine` and `/tmp/rek-evil.json` deleted. The original REK checkout, its `runs/` and `private/`, and `REK-wt/t2` were not modified.

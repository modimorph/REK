# REK v2 track T2: reproduction log of the v1 baseline and integrity fixes

Run date 2026-12-16 (07:50 to about 08:30 UTC), macOS arm64, Python 3.11.12 (uv venv), numpy 2.4.6, pytest 9.2.0. Clean clone of `origin/main` at `56320ff` in `/tmp/rek-clean-20261216T075050Z`. No GPU used.

## 1. Clean-checkout reproduction (README steps verbatim)

| Step | Command | Time | Result |
|---|---|---:|---|
| clone | `git clone https://github.com/modimorph/REK.git` | 1.7 s | HEAD 56320ff |
| venv | `uv venv -p 3.11 .venv` | 0.1 s | ok |
| install | `uv pip install -p .venv/bin/python -e . pytest` | 1.4 s | numpy 2.4.6, pytest 9.2.0 as in `locks/` |
| doctor | `rek doctor --device cpu --json` | 0.7 s | `ok: true` |
| tests | `python -m pytest -q` | 28.2 s | 270 passed, 22 skipped |
| demo | `rek dev --case rms --device cpu --seed 81 --run runs/smoke` | 1.4 s | identified rms q=5, grade DEVELOPMENT_ONLY |
| dev suite | `rek dev --suite v1 --device cpu --seed 82 --run runs/dev` | 9.9 s | 20 identified, 4 abstained |
| dev policies | `rek dev --suite v1 ... --policy active|fixed|grid --run runs/dev-<policy>` | about 10 s, 10 s, 3 s | ok |
| ablation | `rek ablate --run runs/dev-active --dev-runs ...` | 0.6 s | see below |

Expected (results/SUMMARY.md) against got:

| Item | Expected | Got |
|---|---|---|
| Fixture ablation successes (active, fixed, grid) | 25/25, 25/25, 9/25 | 25/25, 25/25, 9/25 |
| Fixture median queries | 4, 5, 2 | 4, 5, 2 |
| Oracle-worker recovered + rejected (active, fixed, grid) | 20+4, 20+4, 4+4 | 20+4, 20+4, 4+4 |
| Oracle-worker total queries | 88, 104, 52 | 88, 104, 52 |
| False accepts | 0 | 0 |
| Dev suite | 20 supported, 4 controls | 20 identified, 4 abstained |
| Test counts | per-group table, 204 passed in total | 270 passed, 22 skipped in one run (see deviations) |

## 2. Replay of the v1 final bundle (copy only)

The bundle `runs/final-20261215T214629Z` and `private/final-20261215T214629Z` were copied from the original checkout into the clean clone's `runs/` and `private/`. A pristine second copy was kept in `/tmp/v1-pristine-copy`.

| Check | Expected | Got |
|---|---|---|
| `replay --verify` on pristine copy | ok | exit 0; chain 55 events head 59ae0b5d...; seal e6b27833...; 12 of 12 CPU reproduced; 12 GPU entries `integrity_verified_execution_unavailable` |
| Manifest root | 7226e2fc...1772e43 | 7226e2fcf68beaeefc74f58f4de19cf9d518b45de702d9d12083b9dbc1772e43 |
| Manifest file count | 197 | 197 (202 files on disk: 197 + manifest.json + .lock + 3 replay outputs, all excluded by rule) |
| `report` on the same bundle (v1 code) | same root | **root changed to e7c90c2f...f75e7b8**, events.jsonl 55 to 56 lines, summary.json and REPORT.md rewritten |

The last row is a v1 defect: `report` is not idempotent and rebuilds the manifest over whatever is on disk. It is fixed in section 3a.

With the T2 code the same pristine bundle gives: `audit` ok, `replay --verify` verdict VERIFIED, root 7226e2fc..., 197 files; `report` returns `already_reported` with the same root.

## 3. Fixes and their tests (branch v2-t2-repro)

Tests: 270 passed, 22 skipped before; 309 passed, 22 skipped after (39 new tests; one existing assertion changed from exit 4 to exit 6 plus a code check).

| Fix | Change | Tests |
|---|---|---|
| a. Report and replay ordering | `replay` always returns a verdict: `VERIFIED`, `PARTIAL_MANIFEST_NOT_BUILT` (exit 0, stderr warning, exit 4 with `--strict`), `REEXECUTION_MISMATCH` (4), `INTEGRITY_FAILED` (6). `report` verifies manifest and chain first; an intact reported run returns the stored root, a failing one exits 6 and changes nothing; `--rebuild` regenerates after the same check and logs the event. The summary records `replay_embedded`. | tests/e2e/test_t2_cli.py: replay_before_report_is_partial_not_silent, report_before_replay_then_replay_verifies_and_keeps_root, report_is_idempotent_and_adds_no_events, report_refuses_to_launder_a_tampered_bundle, report_rebuild_on_intact_bundle_logs_event |
| b. Manifest audit | `rek audit --run` lists extra, missing, modified and renamed files (renamed = same sha256 under a new path). `verify_manifest` now also fails on extra files (v1 ignored them). | test_t2_bundle_integrity.py (extra, missing, modified, renamed, all four, root tamper, unreadable, not built); e2e audit tests |
| c. Corruption handling | 19 stable failure codes (README). Truncated JSONL, corrupt middle record, bad chain link, digest edit, dropped event, missing events, missing or unreadable seal, flipped artifact byte, deleted artifact, changed decision, corrupt replay inputs each give their own code and exit 6. | test_t2_bundle_integrity.py (15 corruption tests, one distinctness test); e2e: truncated, flipped byte, missing seal, bad link, corrupt npz |
| d. Failure replay | `rek replay-failure --run [--target]` re-executes every recorded failed CPU case from the sealed artifact in a fresh process (custodian helper `custodian/failure_replay.py`, read-only) and compares the failure class. Without private data: `needs_private`, exit 4. Seal failure: exit 6. | e2e: numeric_mismatch reproduced, runtime_error reproduced, needs_private, tampered artifact refused, clean run reports no failures |

## 4. Deviations and findings

1. README `ablate --dev-runs runs/dev-active,runs/dev-fixed,runs/dev-grid` needs three runs that no README step creates. The v1 README also names `abl-*` in SUMMARY. Fixed in the new README section (`dev --policy`).
2. SUMMARY test table groups use overlapping `-k` selections and sum to 204 passed; the whole suite is 292 tests (270 passed, 22 device tests skipped without `REK_GPU=1`). The two numbers are not comparable.
3. `rek` refuses run paths outside `<project>/runs/`, so replaying a copied bundle needs the copy under the clone's `runs/` (and `private/` for re-judging).
4. v1 `report` is not idempotent (section 2). It also rebuilt the manifest over tampered files, which would launder tampering. Fixed.
5. v1 `verify_manifest` did not detect extra files. Fixed.
6. v1 replay exit codes: chain, seal and manifest failures exited 4. Now 6 (integrity), 4 only for re-execution mismatch.
7. A planted runtime error in the emitted CPU kernel crashes `seal` itself (replay vectors run at seal time). Failure replay therefore needs a failure that appears only on holdout inputs; the e2e tests raise only for width 4096.
8. `tests/resilience/test_pipeline_resilience.py::test_discover_killed_after_first_decision_resumes_exactly_once` failed once in five full-suite runs (worktree run 1) and passed alone and in the other runs. It is a SIGKILL timing race; not changed.
9. Limits: dropping whole trailing event lines (clean cut at a line boundary) is only detected after the manifest exists (events.jsonl hash). Recorded failed run steps (non-case events and decisions with `internal_error`, `timeout`) are listed with their stored status but not re-executed; only failed CPU cases are re-executed. GPU replay stays integrity-only.

## 5. T2b follow-up

| Item | Result | Test |
|---|---|---|
| Seal-time kernel error | Replay vectors run before `seal.json` and the receipt are written. A kernel error appends `seal_failed`, removes replay outputs, marks the run INVALID, exits 4 (6 for `integrity_error`). | tests/e2e/test_t2b_seal_failure.py::test_seal_time_kernel_error_is_classified_recorded_and_leaves_no_seal |
| SIGKILL flake | Cause: kill between writing `decisions/<id>.json` and appending its `decision` event; resume skipped the file and the event was lost. Resume now appends `decision` with `recovered=true`. Loop of the original test: 2/30 failed before, 0/30 after. | tests/resilience/test_pipeline_resilience.py::test_discover_records_decision_written_but_not_logged_before_kill |
| Failed-step replay | `seal_failed` is re-executed from its recorded artifact. Other failed steps carry `not_replayable:<reason>` (GPU, single-use custodian ledger, write-once receipt, live oracle worker, wall clock, working tree or host state). | test_replay_failure_reexecutes_recorded_seal_failure and the step verdict tests |

## 6. T2c: fixes for the independent review (docs/review-v2-t2.md)

| Finding | Fix | Regression test (fails on e73c036, passes now) |
|---|---|---|
| B1 deleted manifest re-anchors | Custodian write-once `report_NNNN` receipt (manifest file digest, root, chain head); `anchors` command checks seal, results and report receipts; `MANIFEST_MISSING` once the chain holds a `report` event or a receipt exists; report refuses to build when chain, seal or anchors fail | tests/e2e/test_t2c_review_fixes.py: test_b1_* (6 tests) |
| M1 forged replay embedded | `report` runs the replay itself and binds it with a `replay_recorded` chain event; summary embeds only a replay whose digest is in a verified chain event | test_m1_* (3 tests) |
| M2 replay-failure checks only the seal | Runs the full bundle verification first | test_m2_deleted_case_line_blocks_failure_replay |
| M3 audit skips hidden files and symlinks | One shared walk (`walk_bundle`); dot-files and `.partial.` files are members; symlinks are `BUNDLE_SYMLINK` | test_m3_* (4 tests) |
| M4 VERIFIED with 0 re-executions | `REPLAY_VECTORS_MISSING` when the seal lists CPU artifacts and vectors are absent | test_m4_zero_reexecutions_when_replay_vectors_are_gone_fails |
| M5 report appends to a broken chain | `verify_bundle` before any write, manifest or not | test_m5_* (2 tests) |
| m1 exit code | `needs_private` exits 7 | test_minor_needs_private_has_its_own_exit_code |
| m2 malformed manifest | entry shape and `..`/absolute keys validated, `MANIFEST_UNREADABLE` | test_minor_malformed_* and test_minor_manifest_key_escaping_* |
| m3 same-length corrupt last record | `EVENTS_TRUNCATED` only when the file lacks its final newline | test_minor_same_length_corrupt_last_record_is_corrupt_not_truncated |
| m4 distinctness | All 27 codes have a trigger and each trigger yields its code | tests/integrity/test_t2c_code_distinctness.py |

Behaviour changes: `report` now embeds its own replay (`replay_embedded` is true after the first report); `report` tolerates `ANCHOR_RESULTS_MISMATCH` (it records `results_ok` false and awards no points) while `replay` and `audit` fail on it.

v1 final bundle copy under the new checks: `audit` ok, `replay --verify --strict` VERIFIED, root 7226e2fc...1772e43, 197 files, 24 re-executions, anchor status `anchored` (seal and results receipts), 0 report receipts.

Limits: the v1 bundle predates report receipts, so its manifest and chain head are protected only by the chain's own `report` event (a deleted manifest fails with `MANIFEST_MISSING`), not by a custodian receipt; an attacker who also truncates the chain before the `report` event and edits `run.json` can still rebuild a legacy bundle. A crash between the `report` event and the receipt leaves a run that `report` refuses to rebuild. Runs without a `private/<run-id>/` directory are unanchored.

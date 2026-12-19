# T1 notes (custodian author; no A or B structures are written here)

## Separation, exactly
- Read: `SPEC.md` (headings only), `INTERFACES.md`, `src/rek/contracts.py`, `results/SUMMARY.md`, `plan.md`. Not read: `src/rek/investigator`, `src/rek/ir`, `src/rek/emit`, `custodian/challenge.py`, `REK-wt/t4`.
- `custodian_v2/` copies the needed wire helpers (canonical JSON, strict parse, framing, framed digest) and imports nothing from `src/rek` or `custodian/`.
- Secret root: outside every git tree, mode 700. Holds `gen/generate.py` (catalog), `gen/ext_ops.py` (out-of-grammar behaviours), `batches/<b>/secret.json` (salt, entropy, targets, holdout seeds; write-once, 0400), `receipts/`, and later `state/` and `results/`. Generator sources are 0400 and their digests are inside each commitment.
- Same OS user and filesystem: procedurally separated, different agent author, shared filesystem. Not blind.

## Decisions (16 Dec 2026)
- Worker and judge parent are stdlib only: the worker command is exactly `python3 -I ...`, independent of numpy versions. Solver modules run under the repo venv python.
- Truth = scalar float64 evaluation of the node list, rounded to float32. Modules may compute in any precision.
- Tolerance (2e-5, 2e-4) = v1 gpu pair. Measured on the sealed batches: float64 reference modules pass 33/33 supported targets; naive float32 modules fail 2/33 (one-pass variance forms on near-constant rows).
- Holdouts: 9 classes x 12 widths = 108 cases; a "micro" class (scale 1e-6.5 to 1e-4.5) was added after a trial showed some one-percent constant mutations passing at atol 2e-5; after the change none pass (trial and sealed).
- Selected targets carry a secret decoy; every decoy fails on the sealed batches.
- Judge sandbox: `sandbox-exec` denies network, reads of the secret root and writes outside the temp dir. Test `test_sandbox_is_what_blocks_the_secret_read` shows the same module passes when the sandbox is off.
- Charging: attempt charged and marked pending (fsync) before compute; a resend of the pending request after a crash is answered without a second charge.

## Measurements
- `pytest tests/custodian_v2`: 48 passed at 149e733; after the review fixes see AMENDMENT-1 (repo `.venv` python 3.11, numpy 2.4.6, pytest 9.2.0).
- Sealed-batch check (scratch script, not committed): every reference module passes, every decoy and every one-percent constant mutation fails, naive float32 fails 2/33. About 47 s.
- Judge time: about 0.3 to 0.6 s per supported target.

## Open risks
- Shared filesystem: the solver investigator process is not sandboxed while querying; only the judge child is.
- Class counts are public in PREREG.
- Generic probes (call dependence, row coupling, column permutation) catch most negatives; the rest are row-wise, deterministic and equivariant, and need a failed fit to reject.
- The dev oracle state is shared; a reset needs the custodian.
- The judge interpreter comes from `--python`, `REK_JUDGE_PYTHON` or the judge's own `sys.executable` (AMENDMENT-4); no path is built into the code.

## Review fixes (16 Dec 2026, review of 149e733; details in `protocols/v2/AMENDMENT-1.md`)
- Files outside the secret root that held the catalog: `/tmp/rekv2trial/gen` (trial copy, now mode 700, not deleted), and the author's and the reviewer's agent transcripts on the same machine. Test fixtures now delete their generator copies at teardown. The judge sandbox denies reads of the secret root, the agent state folder, `/private/tmp`, `/private/var/folders` (except its workdir) and `tests/`.
- Timing after the floor (throwaway root, x-only targets, 64x1024, end to end over the pipe, best of 2): supported 284.0-293.4 ms (median 290.3, n=14), negative 283.5-293.4 ms (median 289.7, n=10). Before: negatives 32-44 ms, supported 47-71 ms (review M1).
- Kept: a scratch worktree of 149e733 at `/tmp/rekv2-old` used to show the new tests fail there (14/14 fail).

## Batch C (attention, AMENDMENT-2)
- Author did not read `REK-wt/t8`, `docs/attention-*.md` or `src/rek/attn`.
- Sealed check on the real C and attn_dev secrets (judge only, no claims, no oracle state): independent NumPy float64 modules pass 48/48 cases for every supported target; float32 NumPy variants pass too; every C decoy fails.
- Compute cost per work unit, pure Python: in-space targets 12-75 ns, out-of-space up to 505 ns; floor 2 us per unit.
- Round-2 fixes are in their own commit before the C commits (AMENDMENT-1b).

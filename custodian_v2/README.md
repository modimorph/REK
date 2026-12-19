# custodian_v2: independent REK v2 challenge (track T1)

Stdlib-only oracle, judge and commitments for the v2 challenge. Nothing here imports `src/rek` or `custodian/`. Secrets live in the custodian secret root outside git (resolved by the code; override with `REK_CUSTODIAN_V2_HOME`). Wire and prediction formats: `PROTOCOL.md`. Rules, counts and tolerances: `../protocols/v2/PREREG.md`.

## What the solver team gets
- `custodian_v2/PROTOCOL.md` (rek.proto/2 and rek.pred/2).
- Dev batch: `custodian_v2/public/batch_dev.json` (ids) and `custodian_v2/public/dev_reveal.json` (full dev specs, revealed on purpose). Worker: `python3 -I custodian_v2/oracle_worker.py --batch dev` from the repository root.
- Sealed batch A (T5): `custodian_v2/public/batch_A.json` and the worker `python3 -I custodian_v2/oracle_worker.py --batch A`. Batch B (T6) the same with `B`.
- Attention (AMENDMENT-2): public `custodian_v2/public/batch_attn_dev.json` and `attn_dev_reveal.json` with worker `python3 -I custodian_v2/oracle_worker.py --batch attn_dev`; sealed `batch_C.json` with `--batch C`. Prediction modules define `run(q, k, v) -> {"out": ...}`.
- The solver team must not read the secret root, `custodian_v2/NOTES.md` or `tests/custodian_v2/`.

## Commands for the lead (run from the repository root)
1. Check the seal before any run: `python3 -I custodian_v2/verify.py` (exit 0, every line `ok`, `judge-A unused`, `judge-B unused`).
2. Solver writes one rek.pred/2 folder per batch, for example `runs/v2/pred-A/`.
3. Judge once (single use; a second call exits 7):
   `python3 -I custodian_v2/judge.py --batch A --predictions runs/v2/pred-A --out runs/v2/judge-A.json`
   - Solver modules run under `--python`, else `REK_JUDGE_PYTHON`, else the judge's own interpreter (it must have numpy; the canary checks it; the result records the source and a path digest, never the path), inside `sandbox-exec` with no network and no read access to the secret root.
   - The summary prints recovery, correct abstention, false accepts and the result sha256. The result is write-once at `--out` and in the secret root.
   - Before the claim the judge checks the batch commitment, the code commitment (`public/code_commitment.json`: source digests, tolerances, secret-root path digest) and runs a canary module under the interpreter. A failure exits 3 and burns nothing. A crash after the claim writes a write-once `judge_error` result and exits 6. A second run exits 7.
   - Sealed batches are judged only from the committed secret-root path. A same-user copy of the root at that path with receipts removed is still possible: the separation is procedural.
4. Batch B after T6: the same with `--batch B`, a new predictions folder and a new `--out`.
5. Batch C (single use): `python3 -I custodian_v2/judge.py --batch C --predictions runs/v2/pred-C --out runs/v2/judge-C.json`; attn_dev is repeatable like dev.
6. Dev judging is repeatable: `python3 -I custodian_v2/judge.py --batch dev --predictions <dir> --out <new file>`.

Oracle state (budgets, replays) persists in the secret root per batch. Dev state is shared by all dev sessions; ask the custodian to reset it.

## Tests
`.venv/bin/python -m pytest tests/custodian_v2 -q` (needs numpy and pytest; the worker and judge themselves need only `python3`). Tests use a throwaway secret root drawn by the real generator, never the sealed batches' state.

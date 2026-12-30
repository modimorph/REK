# REK v1: Reverse Engineer Kernels

REK takes an opaque row-wise tensor function, asks it a bounded number of questions, and names the operation or abstains. It then emits independent CPU (NumPy) and GPU (Triton) implementations, checks them on unseen inputs, measures the GPU kernel against a matched PyTorch baseline, and leaves a hash-chained evidence bundle. The build contract is [SPEC.md](SPEC.md). Frozen module interfaces are in [INTERFACES.md](INTERFACES.md).

Results of the first sealed run (12/12 recovered, 4/4 controls rejected, 12/12 Triton kernels validated on the RTX 4090; read the disclosures): [results/SUMMARY.md](results/SUMMARY.md).

## What it does, in one picture

```mermaid
flowchart LR
  F[freeze: solver hash + custodian task commitment] --> D[discover: investigator queries the oracle worker over framed stdio]
  D --> S[seal: decisions + emitted CPU and Triton sources hashed]
  S --> E[evaluate: custodian verifies both commitments, judges 192 holdout matrices per target on CPU and on the RTX 4090]
  E --> B[bench: paired CUDA-event timing vs PyTorch eager]
  B --> R[report: summary.json, REPORT.md, manifest root]
  R --> P[replay --verify: chain, manifest, seal, CPU re-execution]
```

- The solver (`src/rek`) never imports `custodian/`. It reaches the hidden functions only through `custodian/oracle_worker.py`, a separate process with a 16-query, 65,536-element, 30-second cap per target. Caps survive restarts.
- The catalog is closed: `rms`, `layer`, `l2`, `rms_out` (each with a continuous epsilon in [1e-7, 1e-3]), `softmax`, `silu`, `gelu_exact`, `gelu_tanh`. Anything else must be abstained.
- GPU path: one Triton program per row, masked tails, float32 accumulation, epsilon as a literal. Custom dispatch is proven with `torch.profiler` kernel names. A torch-ops wrapper would only count as a graph baseline.

## Setup (tested on macOS arm64, Python 3.11.12)

```sh
uv venv -p 3.11 .venv            # or: python3.11 -m venv .venv
uv pip install -p .venv/bin/python -e . pytest   # numpy 2.4.6, pytest 9.2.0 were used (locks/cpu-macos-arm64.txt)
.venv/bin/python -m rek doctor --device cpu --json
```

No network service, model API key or GPU is needed for the CPU track.

## One-command public CPU demo

```sh
.venv/bin/python -m rek dev --case rms --device cpu --seed 81 --run runs/smoke
```

About 1 s. It creates a public development challenge (known epsilon), recovers it, emits CPU code, judges 192 holdout matrices, replays and writes `runs/smoke/REPORT.md` (labelled DEVELOPMENT_ONLY).

Full public development suite (20 supported cases, 4 controls): `.venv/bin/python -m rek dev --suite v1 --device cpu --seed 82 --run runs/dev` (a few seconds on CPU).

## Real-device validation (RTX 4090)

The GPU runner executes over ssh on a Linux (WSL2) Python with torch and Triton. Configure it locally, outside version control:

```sh
mkdir -p private && cat > private/gpu.json <<'EOF'
{"ssh_host": "<host>", "remote_dir_windows": "<C:/path/rek>", "remote_dir_wsl": "</mnt/c/path/rek>",
 "wsl_exe": "<path to wsl.exe>", "distro": "Ubuntu-24.04", "python": "<linux python with torch+triton>", "timeout_s": 450}
EOF
.venv/bin/python -m rek doctor --device gpu --json          # compiles and validates a tiny RMSNorm kernel, exit 3 if unavailable
REK_GPU=1 .venv/bin/python -m pytest tests/backend -m device -q   # 22 device tests, about 60 s
```

Tested device stack: `locks/gpu-wsl-rtx4090.txt` (torch 2.14.1+cu132, Triton 3.8.0, driver 617.42, sm_89). Without the config file every GPU step reports `blocked` / exit 3 and the CPU track continues.

v2 device matrix (560 checks; evidence in `results/v2-device/final-27703c3.json`): on a CUDA host with torch and triton run `PYTHONPATH=src:. python tests/v2/device_matrix.py out.json` from the repo root. It prints `MATRIX 560 fail 0 ...` when all checks pass.

## Final sealed run

```sh
R=runs/final-$(date -u +%Y%m%dT%H%M%SZ)
.venv/bin/python -m rek freeze --protocol protocols/v1 --run $R      # custodian draws 12 supported + 4 controls with fresh entropy
.venv/bin/python -m rek discover --run $R                            # 16 decisions, solver never sees labels
.venv/bin/python -m rek seal --run $R                                # decisions, IR, CPU and Triton sources hashed
.venv/bin/python -m rek evaluate --run $R                            # single use; verifies both commitments first
.venv/bin/python -m rek bench --run $R                               # first eligible target, 3 shapes, 30 paired blocks each
.venv/bin/python -m rek checks --run $R --gpu                        # pytest groups recorded to checks/tests.json
.venv/bin/python -m rek ablate --run $R --dev-runs runs/dev-active,runs/dev-fixed,runs/dev-grid
.venv/bin/python -m rek replay --run $R --verify                     # chain, seal, CPU re-execution; verdict PARTIAL_MANIFEST_NOT_BUILT (exit 0, warning on stderr)
.venv/bin/python -m rek report --run $R                              # summary.json, REPORT.md, manifest.json; refuses a bundle that already fails verification
.venv/bin/python -m rek replay --run $R --verify --strict            # verdict VERIFIED only with chain, seal, manifest and re-execution all good; output goes to replay/, outside the manifest
.venv/bin/python -m rek audit --run $R                               # lists extra, missing, modified and renamed files against the manifest
```

Time: freeze/discover/seal take seconds; evaluate takes about 3 minutes with the GPU (one batched remote job, about 20 MB of results); bench about 1 minute. Peak GPU memory for these tests is well under 1 GB.

Integrity failures now exit 6 (v1 exited 4): update v1 scripts that test for 4.

Exit codes: 0 ok (including legitimate abstention), 2 contract error, 3 backend unavailable, 4 verification failed (re-execution mismatch, `--strict` partial replay, `audit` with no manifest), 5 budget or interruption, 6 integrity violation, 7 `replay-failure` could not run because `private/<run-id>/` is absent (`needs_private`).

Integrity failures carry a stable code in `integrity_failures` (replay) or `failures` (audit): `EVENTS_MISSING`, `EVENTS_TRUNCATED`, `EVENTS_CORRUPT_RECORD`, `CHAIN_SEQUENCE_GAP`, `CHAIN_BROKEN_LINK`, `CHAIN_DIGEST_MISMATCH`, `SEAL_MISSING`, `SEAL_UNREADABLE`, `SEAL_DIGEST_MISMATCH`, `SEAL_DECISIONS_DIFFER`, `ARTIFACT_MODIFIED`, `ARTIFACT_MISSING`, `MANIFEST_UNREADABLE`, `MANIFEST_ROOT_MISMATCH`, `MANIFEST_FILE_MODIFIED`, `MANIFEST_FILE_MISSING`, `MANIFEST_FILE_EXTRA`, `MANIFEST_FILE_RENAMED`, `REPLAY_EVIDENCE_UNREADABLE`, `MANIFEST_MISSING`, `BUNDLE_SYMLINK`, `ANCHOR_SEAL_MISMATCH`, `ANCHOR_RESULTS_MISMATCH`, `ANCHOR_REPORT_MISMATCH`, `ANCHOR_UNREADABLE`, `REPLAY_RECORD_MODIFIED`, `REPLAY_VECTORS_MISSING`, `ANCHOR_PINNED_MISMATCH`, `ANCHOR_CHAIN_TRUNCATED`, `RUN_ID_MISMATCH` (30 codes).

Anchoring: when `private/<run-id>/` exists, every verifying command (`report`, `replay`, `audit`, `replay-failure`) asks the custodian (`custodian/cli.py anchors`) to compare the seal and results files with its write-once receipts, and the manifest file and the event-chain head with the write-once `report_NNNN` receipt that `report` writes after building the manifest. Without `private/`, the status is `unanchored` and only the bundle-internal checks run. A missing manifest is `MANIFEST_MISSING` as soon as the chain holds a `report` event or a report receipt exists. Every file under the run directory except `manifest.json`, `.lock` and `replay/` is a manifest member, dot-files and `.partial.` files included; symbolic links anywhere are findings. `report` runs its own replay, records it in `replay/` and in the chain (`replay_recorded` with the file digest) and embeds only a replay whose digest is in a verified chain event. `rek replay` output saved under `replay/` is informational.

Order of report and replay: replay before report gives `PARTIAL_MANIFEST_NOT_BUILT`; report on an already reported, intact run is a no-op that returns the stored root (`report --rebuild` regenerates and logs the event); report on a bundle that fails verification exits 6 and changes nothing. Replay after report gives `VERIFIED`.

Failure replay: `.venv/bin/python -m rek replay-failure --run $R [--target ID]` re-runs every recorded failed CPU case from the sealed artifact (needs `private/<run-id>/`) and checks that the failure class is the same. Without the private directory it reports `needs_private` and exits 7. It first runs the full bundle verification and exits 6 when that fails. It also re-executes a recorded failed run step when that step is pure CPU and deterministic (a kernel error at seal time, event `seal_failed`); every other failed step gets an explicit `not_replayable:<reason>` verdict in `failed_steps`. A kernel error at seal time exits 4 (6 for `integrity_error`), marks the run INVALID and leaves no seal.

## Tests

```sh
.venv/bin/python -m pytest -q                 # CPU suite, no GPU needed (device tests skip)
REK_GPU=1 .venv/bin/python -m pytest -q -m device tests/backend
```

Groups (`python -m rek checks`): contract, isolation, budget, ir, numerical, science, emitter, device, timing, integrity, resilience, reporting.

## Reproduce from a clean checkout

Commands below were run from a clean shell on macOS arm64 (Python 3.11.12, uv). Timings and the comparison with `results/SUMMARY.md` are in [docs/reproduction-v2.md](docs/reproduction-v2.md).

```sh
git clone https://github.com/modimorph/REK.git rek-clean && cd rek-clean     # about 2 s
uv venv -p 3.11 .venv                                                        # about 0.1 s
uv pip install -p .venv/bin/python -e . pytest                               # about 1.4 s
.venv/bin/python -m rek doctor --device cpu --json                           # about 0.7 s
.venv/bin/python -m pytest -q                                                # about 50 s: 309 passed, 22 skipped (device tests need REK_GPU=1); v1 at 56320ff had 270 passed, 22 skipped
.venv/bin/python -m rek dev --case rms --device cpu --seed 81 --run runs/smoke        # about 1.4 s
.venv/bin/python -m rek dev --suite v1 --device cpu --seed 82 --run runs/dev          # about 10 s
for p in active fixed grid; do .venv/bin/python -m rek dev --suite v1 --device cpu --seed 82 --policy $p --run runs/dev-$p; done   # about 10 s each for active and fixed, 3 s for grid
.venv/bin/python -m rek ablate --run runs/dev-active --dev-runs runs/dev-active,runs/dev-fixed,runs/dev-grid   # under 1 s
```

Expected from `results/SUMMARY.md`: ablation successes active 25/25, fixed 25/25, grid 9/25 (in-process fixture); on the oracle worker 88, 104 and 52 total queries for active, fixed and grid. The three `dev-<policy>` runs are required by `ablate --dev-runs`; the v1 README did not say how to create them.

## Failure recovery

- A killed `discover` resumes: decided targets are skipped; the worker replays identical request IDs without new attempts.
- After `seal`, discovery can never reopen (state machine). A changed decision, artifact or solver file makes `evaluate` exit 6 and marks the run INVALID.
- A transient GPU transfer failure is retried once with identical bytes; both attempts are logged in `events.jsonl`.
- A new challenge always needs a new run id. A repaired algorithm gets fresh tasks.

## What needs the custodian

`freeze` (creates the challenge and private manifest under `private/<run-id>/`), the oracle worker, and `evaluate` (judging and scoring). Replay of integrity and CPU re-execution needs only the run bundle. Re-judging needs the private directory.

## Claims and their limits

- Evaluation is **procedurally separated**, not independently blind: one author wrote solver and custodian, and both share a filesystem.
- v1 is closed-set identification with rejection over eight public families. It says nothing about arbitrary kernels.
- Holdout passes mean `verified_on_suite` for the stated domain and tolerances, never a proof.
- Timing measures synchronized CUDA-event time around repeated host-launched calls, including Python dispatch; it is not device-only kernel time. Ratios describe one session on one card.
- See `results/SUMMARY.md` for the unresolved limitation with the highest value.

## Authorship and license

Code written for this build under the operator's direction. No license chosen yet; distribution terms are for the owner to decide.

## Anchoring, round 2

- `anchors/pinned.json` pins runs issued before report receipts existed (the v1 final bundle): manifest root, file count, chain length and head. A pinned run must match; `report --rebuild` is refused for it.
- `report` writes an `intent_NNNN` receipt (chain head before the `report` event) and then the final `report_NNNN` receipt. A crash between them is recovered by running `report` again. The results receipt records the chain position at scoring; a shorter chain is `ANCHOR_CHAIN_TRUNCATED`.
- The custodian folder is found by the chain `run_id`; directory name, chain `run_id` and manifest `run_id` must be identical (`RUN_ID_MISMATCH`). Copy a bundle to another name and it no longer verifies.
- `replay` returns `VERIFIED_UNANCHORED` (exit 0, exit 4 with `--strict`) when neither `private/<run_id>/` nor a pin exists.
- `report --suffix` writes under `replay/`. Root-level `REPORT.<sfx>.md` and `summary.<sfx>.json` from older runs are moved to `replay/quarantined-*` by the next `report`.

## v2 additions

Results, limits and disclosures of the v2 expansion: [results/SUMMARY-v2.md](results/SUMMARY-v2.md). The v1 summary stays in `results/SUMMARY.md`. The independent evaluation numbers (batches A, B and C, all judged) are in that file.

Optional install for the float32 normalisation bound checks (their tests skip without it): `pip install -e ".[verify]"` (mpmath>=1.4.1).

New commands (usage lines checked with `--help`):

```sh
.venv/bin/python -m rek audit --run RUN [--json]
.venv/bin/python -m rek replay-failure --run RUN [--target TARGET] [--json]
.venv/bin/python custodian/cli.py anchors --private PRIVATE --run RUN
.venv/bin/python -m rek v2-solve --worker-cmd WORKER_CMD --out OUT [--targets TARGETS] [--worker-cwd WORKER_CWD]
.venv/bin/python -m rek attn-solve --worker-cmd WORKER_CMD --out OUT [--cwd CWD] [--only ONLY]
```

- `audit` lists extra, missing, modified and renamed files of a run bundle. `replay-failure` re-executes recorded failed cases. `anchors` (the custodian command, not a `rek` subcommand) compares a run with the custodian's write-once receipts.
- `v2-solve` and `attn-solve` are available together in this integration; `PYTHONPATH=src .venv/bin/python -m rek attn-solve --help` runs there.
- GPU steps need `private/gpu.json` (see Real-device validation above). Without it they report `blocked`.

## REK-90 integration

See [the CPU study](docs/neon90.md) and its two JSON reports for gated MLA schedule selection. The development sets for the historical discovery results and the six REK-90 synthetic evaluation shapes measure different tasks.

Commit SHAs in this section are from the earlier copy of this repository; [docs/HISTORY.md](docs/HISTORY.md) maps them. The integration starts from the PR 11 merge `db48c06`. The original GELU emitter and original certificates at historical `b61fa35` are available byte-for-byte at `d771ec14727edfcc4627a5044ffade3d4464ec5b`. Use a full clone for provenance checks. The next snapshot brings in the remaining v2 changes through historical `da0c879`. The local source revisions named in historical reports are preserved as experiment metadata. Their intermediate history and private fixtures are excluded. Both the paired benchmark and provenance tests resolve the new baseline. No numerical gates changed.

For CPU verification use Python 3.11.12 and install `uv pip install -p .venv/bin/python -e '.[test,verify,cpu-fast]' numpy==2.4.6 scipy==1.17.1 mpmath==1.4.1 pytest==9.2.0`. Run `.venv/bin/python -I -m pytest -q -rs`. Secret-dependent and hardware-dependent tests require separately authorized environments.

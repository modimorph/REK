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
.venv/bin/python -m rek replay --run $R --verify                     # chain, seal, CPU re-execution (manifest not built yet)
.venv/bin/python -m rek report --run $R                              # summary.json, REPORT.md, manifest.json
.venv/bin/python -m rek replay --run $R --verify                     # now also verifies the manifest; output goes to replay/, outside the manifest
```

Time: freeze/discover/seal take seconds; evaluate takes about 3 minutes with the GPU (one batched remote job, about 20 MB of results); bench about 1 minute. Peak GPU memory for these tests is well under 1 GB.

Exit codes: 0 ok (including legitimate abstention), 2 contract error, 3 backend unavailable, 4 verification failed, 5 budget or interruption, 6 integrity violation.

## Tests

```sh
.venv/bin/python -m pytest -q                 # CPU suite, no GPU needed (device tests skip)
REK_GPU=1 .venv/bin/python -m pytest -q -m device tests/backend
```

Groups (`python -m rek checks`): contract, isolation, budget, ir, numerical, science, emitter, device, timing, integrity, resilience, reporting.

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

# REK v1 frozen interfaces (interface_version `rek.iface/1`)

Shared, read-only after freeze. Breaking changes need a version bump by the coordinator.

## Shared modules (coordinator owns, workers import only)
- `src/rek/contracts.py`: `canonical_json`, `loads_strict`, `sha256_hex`, `framed_digest`, `record_digest`, `validate_matrix`, `matrix_to_bytes`, `matrix_from_bytes`, `checked_byte_count`, `make_ir`, `validate_ir`, `ir_digest`, `compare(expected, actual, path)` with path in `fit|cpu|gpu`, `write_frame`, `read_frame`, constants (`FAMILIES`, `NORM_FAMILIES`, `EPS_MIN/MAX`, `QUERY_CAP=16`, `ELEMENT_CAP=65536`, `SOLVER_SECONDS_CAP=30`, `TOLERANCES`, `PRED_STATUSES`, `FAILURE_CLASSES`, exit codes), errors `ContractError`, `IntegrityError`, `BudgetError`.
- `src/rek/evidence/store.py`: `RunStore(root)` with `lock()`, `event(...)`, `put_artifact(bytes, name) -> sha256`, `set_state`, `require_state`, `build_manifest`, `verify_manifest`, `verify_chain`; `atomic_write_json`, `atomic_write_bytes`, `read_json`, `append_jsonl`, `read_jsonl`.

## Oracle wire protocol `rek.proto/1` (framed stdio)
Frame = 4-byte big-endian header length, canonical JSON header (<= 8 KiB), then exactly `byte_count` raw bytes.
- Request: `{"rev":"rek.proto/1","op":"list"|"describe"|"query"|"close","request_id":str,"target_id":str?,"dtype":"float32","shape":[r,w],"byte_count":n,"sha256":hex}`. Only `query` carries a payload. Extra or missing keys = uniform error.
- Response ok: `{"rev","status":"ok","request_id","dtype","shape","byte_count","sha256"}` + float32 payload. `list` returns `{"rev","status":"ok","request_id","targets":[ids],"byte_count":0}`. `describe` returns `{"rev","status":"ok","request_id","contract":{...},"byte_count":0}`.
- Response error (uniform): `{"rev","status":"error","request_id","error":"rejected"|"budget_exhausted"|"integrity","byte_count":0}`. No exception text, paths, formulas, seeds or timing.
- Budget per target: 16 query attempts (rejected ones count), 65,536 submitted elements, 30 s wall from that target's first query. Counters are durable (fsync) before a reply. Same request_id + same bytes = replay recorded answer, no new attempt. Same request_id + changed bytes = `integrity`.

## Oracle client (oracle custodian writes, investigator uses)
`src/rek/oracle/client.py`: `OracleClient(cmd: list[str])` spawns the worker; `.list_targets() -> list[str]`, `.describe(tid) -> dict`, `.query(tid, x: np.ndarray, request_id: str) -> np.ndarray` raising `QueryRejected(code)`; `.close()`. Never imports `custodian`.

## Custodian (separate tree `custodian/`, never imported by `src/rek`)
- `custodian/reference.py`: independent scalar float64 references for 8 families and 4 controls.
- `custodian/challenge.py`: `create_final(private_dir, public_dir, entropy=None) -> dict public` and `create_dev(private_dir, public_dir, cases, seed) -> dict public`. Public = commitment digest, shuffled opaque IDs, worker command, contract. Private = salt, assignments, parameters, entropy.
- `custodian/oracle_worker.py`: `python -I custodian/oracle_worker.py --run-id <run-id>`; the worker resolves `private/<run-id>` (or `REK_PRIVATE_ROOT`) itself, so public files carry no path.
- `custodian/holdout.py`: `cases(private_dir, tid) -> list[(case_id, x)]` 192 per target (12 widths x 2 rows x 8 classes); `expected(private_dir, tid, case_id) -> float32`.
- `custodian/judge.py`: `verify_commitments(...)`, `judge_cpu(...)`, `judge_gpu_outputs(...)`, `score_decisions(...)`.

## Investigator (`src/rek/investigator/`)
`solve(client, tid, policy="active"|"fixed"|"grid", seed=0) -> prediction` where prediction has `id, status, ir_or_null, parameter_interval, observations, rejected_alternatives, residual_summary, budget_used, stop_reason, solver_hash` and `status` in `PRED_STATUSES`.

## Emitters and backends
- `src/rek/emit/cpu.py`: `render_cpu(ir) -> bytes` standalone NumPy module with `run(x)`.
- `src/rek/emit/triton_gpu.py`: `render_triton(ir) -> bytes` standalone Triton module with `run(x_cuda_tensor) -> tensor`, `KERNEL_NAME`, `CONFIG`.
- `src/rek/backends/cpu.py`: `run_cpu_module(source_path, inputs: dict[str, ndarray]) -> dict[str, ndarray]` in a fresh `python -I` subprocess.
- `src/rek/backends/remote_gpu.py`: `validate_on_gpu(job_id, bundles, inputs, determinism_cases=None, bundle_cases=None) -> (outputs, evidence)`, `bench_on_gpu(job_id, name, source_bytes, ir) -> records`; host and paths come from the untracked `private/gpu.json` or `REK_GPU_CONFIG`.

# rek.proto/2 and rek.pred/2 (solver-facing text, shared verbatim with the solver team)

## Transport
- The worker speaks framed stdio. Start it from the repository root: `python3 -I custodian_v2/oracle_worker.py --batch <A|B|dev>`. It needs only the Python standard library. It finds its secrets itself; the solver passes no path.
- Frame = 4-byte big-endian header length (1 to 8192), then the header as canonical JSON (UTF-8, sorted keys, no spaces, no NaN or Infinity, no duplicate keys), then exactly `byte_count` raw payload bytes.
- Tensors are little-endian float32, C order. Payload limit: 2,129,920 bytes per frame.

## Requests (key sets are exact; an extra or missing key is an error)
| op | header keys |
|---|---|
| list | `rev`, `op`, `request_id`, `byte_count` (0) |
| describe | `rev`, `op`, `request_id`, `target_id`, `byte_count` (0) |
| query | `rev`, `op`, `request_id`, `target_id`, `inputs`, `byte_count` |
| close | `rev`, `op`, `request_id`, `byte_count` (0) |

- `rev` = `"rek.proto/2"`. `request_id` = 1 to 64 characters from `[A-Za-z0-9._:-]`.
- Query `inputs` = list of `{"name": "x"|"r"|"w"|"b", "dtype": "float32", "shape": [...], "byte_count": n, "sha256": hex}`. The set of names must equal the target's contract inputs; any order is accepted. The payload is the input bytes concatenated in the listed order; header `byte_count` = their sum.
- Shapes: `x` and `r` are `[rows, width]` with 1 <= rows <= 64 and 1 <= width <= 4096; `w` and `b` are `[width]`. Values must be finite with |v| <= 4096.

## Responses
- list: `{"rev","status":"ok","request_id","targets":[ids],"byte_count":0}`.
- describe: `{"rev","status":"ok","request_id","contract":{"inputs":[names in x,r,w,b order],"outputs":["out"] or ["out","residual"],"dtype":"float32","rows":[1,64],"width":[1,4096],"abs_bound":4096.0,"budget":{"queries":24,"elements":131072,"seconds":60.0}},"byte_count":0}`.
- query ok: `{"rev","status":"ok","request_id","outputs":[{"name","dtype":"float32","shape":[rows,width],"byte_count","sha256"}],"byte_count":total}` + output bytes concatenated in the listed order. Outputs may contain inf or NaN when the hidden function produces them.
- close: `{"rev","status":"ok","request_id","byte_count":0}`; the worker then exits.
- error (uniform): `{"rev","status":"error","request_id","error":"rejected"|"budget_exhausted"|"integrity","byte_count":0}`. No text. `request_id` is `""` when the request had no valid one. A broken frame (bad length, bad JSON, bad `byte_count`) gets one `rejected` frame and the worker exits with code 2.

## Budget per target (durable across worker restarts)
- 24 query attempts (a rejected query on a valid target counts), 131,072 submitted elements (sum over all input tensors), 60 s wall time from that target's first query.
- Same `request_id` + same header and bytes = the recorded answer is replayed; no new charge. Same `request_id` + changed header or bytes = `integrity`. A per-input sha256 mismatch = `integrity`.
- An attempt and its elements (taken from the header shapes) are charged together, in one durable write, before the payload is decoded or the target computes. A query that would pass the element cap gets `budget_exhausted` and is never computed. If the worker dies before it answers, resending the same request with the same `request_id` (even after other requests) gets the answer without a second charge.
- Response floor (amendment 1): a computed query answer is not sent before 0.02 s + 4 us x rows x width after the request was read. The floor is the same for every target; replays and errors are not delayed.

## Prediction format rek.pred/2 (one file per target)
- Folder with `<target_id>.json` per target: `{"target_id": str, "status": "identified"|"abstained", "expression": str|null, "cpu_module": "<file>.py"|null, "queries_used": int}`. Exact key set.
- `identified` needs `expression` (recorded, not scored) and `cpu_module`: a plain file name (`[A-Za-z0-9_][A-Za-z0-9_.-]*\.py`, no directories, no symlinks) in the same folder.
- The module defines `run(**inputs) -> dict` mapping each contract output name to a float32 `numpy.ndarray` of shape `[rows, width]`. Inputs arrive as keyword arguments in varying order. Internal precision is free.
- The judge runs the module in a fresh `python -I -B` process under `sandbox-exec`: empty environment, a temporary working directory, no network, no new processes, no reads of the custodian's files, `~/.claude`, `/private/tmp`, `/private/var/folders` outside its workdir, or `tests/`. Results return over a pipe as length-prefixed frames; a missing, short, extra or out-of-order record fails the target.

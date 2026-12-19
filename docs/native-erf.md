# Native erf/erfc for the CPU paths

## What changed
- `scipy.special.erf` (v2) and `erfc` (v1 exact GELU) replace the per-element `np.frompyfunc(math.erf)` callback when scipy imports.
- Fallback is the old NumPy + `math` path, same code, used when scipy is missing.
- Touched: `src/rek/v2/ir.py`, `src/rek/v2/emit_cpu.py`, `src/rek/emit/cpu.py`, `pyproject.toml` (extra `cpu-fast = ["scipy>=1.11"]`).
- Emitted modules import scipy only when they use erf/erfc. Source bytes of every other kernel are unchanged (checked: 7 of 8 v1 families byte-identical to HEAD; v2 non-erf graphs render no scipy text).
- Emitted source is still deterministic. The backend is chosen at import time, not in the bytes. Each erf module exposes `ERF_BACKEND` (`scipy.special.erfc`, `scipy.special.erf`, `math.erfc` or `math.erf`). `rek.v2.ir.erf_backend()` reports the in-process backend.
- Oracles stay on `math` and `mpmath` (`investigator/models.py`, `verify/references.py`, `tests/custodian_v2/emit_np.py`). They were not touched.

```mermaid
flowchart LR
    A[erf/erfc call] --> B{scipy.special importable?}
    B -- yes --> C[compiled ufunc, float64 array]
    B -- no --> D[frompyfunc math.erf, one Python call per element]
    C --> E[np.asarray float64, same shape]
    D --> E
```

## Semantics kept
- Input cast to float64, output float64 `ndarray` (0-d for scalars). Final float32 cast stays in the module.
- Tails, NaN, ±inf, ±0, subnormals: tested in `tests/test_native_erf.py` against the `math` path and `mpmath`.
- scipy and libm differ by at most a few ulp of float64 (test bound 4e-16 absolute on erf; float32 outputs agree within 2^-22 relative). Outputs are not bit-identical to the old path in float64, only after the float32 cast in most cases. A sealed run that pins bytes of GELU outputs needs a re-check.

## Certificate re-run
The v1 `gelu_exact` source digest changed (05c629a7cf66 -> a60dc9ca7ae8), so `tests/verify/test_certificates.py` failed on the pinned digest. I re-ran the CPU-only exhaustive certificates for `gelu_exact` (`python -m rek.verify.exhaustive --family gelu_exact --domain float32_all` and `float16_all`, scipy 1.17.1, no GPU, no sealed run). Result: all 2^32 float32 patterns, max error 0.5 ulp, zero non-finite or NaN failures, counts and worst cases identical to the committed math-path certificate. Only digest, worker count and elapsed time differ. The certificate now covers the scipy build on this machine.

## Benchmark
Command: `.venv/bin/python tests/bench_native_erf.py --out docs/native-erf-bench.json`. Raw numbers: `docs/native-erf-bench.json`.
Machine: Apple M2 Pro, macOS, Python 3.11.12, numpy 2.4.6, scipy 1.17.1. One session, one machine, medians of 9 timed blocks. "Previous" for v1 is the real HEAD emitter output; for v2 it is the same module with scipy hidden (identical code to the old path).

Steady cost per call, microseconds, emitted GELU:

| Shape | v1 previous | v1 native | v2 previous | v2 native | Speed-up |
|---|---|---|---|---|---|
| 1x16 | 6.1 | 4.9 | 7.3 | 5.9 | 1.2-1.3x |
| 1x256 | 19.0 | 6.9 | 20.3 | 7.4 | 2.8x |
| 1x4096 | 224.7 | 46.2 | 224.1 | 41.7 | 4.9-5.4x |
| 8x4096 | 1748 | 448 | 1745 | 400 | 3.9-4.4x |
| 64x4096 | 14994 | 3659 | 14640 | 3256 | 4.1-4.5x |
| 512x4096 (v2 only) | - | - | 117453 | 26046 | 4.5x |

`IR.evaluate` of the same GELU: 1x4096 231.6 -> 52.0 us; 64x4096 14749 -> 3266 us.

Cold cost, fresh `python -I` process, median of 7:
- Importing scipy.special adds about 95 ms at module load (load 0.07 ms -> about 95-99 ms; process wall 77 ms -> 174 ms at 1x16).
- First call gets cheaper: 14 ms -> 0.1 ms at 1x16 and 32 ms -> 6 ms at 64x4096 (the old path also paid a cold-start in `frompyfunc`).
- Break-even: a 1x16 job never recovers the 95 ms in one short process (wall 77 -> 174 ms). A 64x4096 process breaks even after about 9 calls (95 ms / 11 ms saved per call); one call alone: 112 -> 177 ms wall, slower.

Honest reading: native erf wins in long-lived or repeated use and on any batch over about 256 elements. A one-shot tiny batch in a fresh process is slower by the import cost.

## Language and backend selection rules (project level)
1. Default: Python + NumPy float64 with a final float32 cast. Portable, reviewable, no build step.
2. If a profile shows a per-element Python callback (`frompyfunc`, loops) is the bound, first look for an existing compiled ufunc (scipy.special, numpy). This change is that case. Measured gain 4-5x at 4096 elements and up.
3. Optional accelerators go behind an optional extra with a pure fallback. The emitted file must run without them and must not import them unless it uses them.
4. Choose a compiled language (C, Rust) or Numba only when (a) a profile of the real kernel shows a bound that no existing compiled routine closes, (b) the estimated end-to-end gain is at least 1.2x, and (c) the build and upkeep fit the delivery. None of these was tested here; treat C/Rust/Numba as untested options.
5. Oracles and verification references stay on `math`/`mpmath`, never on the accelerated path.
6. Every accelerated path ships with: fallback test, parity test against an independent reference, edge cases, and a reproducible benchmark with cold and steady numbers.

## Verify
- `.venv/bin/python -m pytest tests/test_native_erf.py -q` (16 tests, both scipy available and hidden).
- `.venv/bin/python tests/bench_native_erf.py`.

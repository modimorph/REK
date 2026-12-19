# Exact-GELU CPU evaluation: baseline vs accelerated

Status: complete for the scope below. Partial items are marked. Machine-readable twin: `results/gelu-evaluation.json`.
Scope: CPU only, one Apple M2 Pro, one session. No GPU or v2 device claim is made.

## 1. What was evaluated

| | Baseline ("original") | Accelerated |
|---|---|---|
| Source commit | `b61fa35d67ede312a1ad93597ac97df1ed7be807` | `3ba33cdc367b8e8850bbbc12b226d02cd27b2506` |
| Evaluated commit (adds provenance files) | - | `5210d25f378d177d3c6250f4319cef8a220b7fc6` |
| Emitted source SHA-256 | `05c629a7cf66d407f0a785da810d121ffd5bc72097da3208e1efd34263d41cb9` | `a60dc9ca7ae87d4a2ccaf54db67207abf02a12bb0b1491aa09381c1cc83c6435` |
| erfc backend | `math.erfc` through `np.frompyfunc`, one Python call per element | `scipy.special.erfc`; falls back to `math.erfc` when scipy is missing |

Changes from baseline to accelerated (`git diff --stat b61fa35 5210d25`): `src/rek/emit/cpu.py`, `src/rek/v2/emit_cpu.py`, `src/rek/v2/ir.py` (native erf/erfc), `pyproject.toml` (new extra `cpu-fast = ["scipy>=1.11"]`), re-generated accelerated certificates, original certificates restored under `results/verify/original/`, a registry, docs, and four new test or benchmark files.

### Registry (`results/verify/gelu-implementations.json`, schema `rek.gelu_implementations.v1`, SHA-256 `23488b4f45789048f0872b10efc1638a2dff80ec548245ae2c8a92b165b6a75e`)

| Certificate | Path | SHA-256 |
|---|---|---|
| original, float16_all | `results/verify/original/exhaustive_gelu_exact_float16_all.json` | `8d0a8bedc935166b0c74c49214733e544464e277df113b61d9a914f73bd8d310` |
| original, float32_all | `results/verify/original/exhaustive_gelu_exact_float32_all.json` | `683193dd80c11ff3f7de8c07380fc44f1ff25183c49d3c7c5735ec1ca72f40ac` |
| accelerated, float16_all | `results/verify/exhaustive_gelu_exact_float16_all.json` | `21bfdc9c45300d944c14287943188e2313ba17e9f61afb581e52f64522fd802d` |
| accelerated, float32_all | `results/verify/exhaustive_gelu_exact_float32_all.json` | `3d8deccaf95e9a9e29686d9477bbef74a5dde769fb731cb1b8e8bb1a6b6c6acd` |

Registry limits, quoted in meaning: each certificate covers only its own source digest, machine and numpy build. The accelerated certificates are not recorded as covering the `math.erfc` fallback runtime. The certificate JSON does not record the backend; the scipy backend for the accelerated certificate comes from the commit record, not from the file.

## 2. Acceptance tests unchanged

`git diff --diff-filter=MD --name-status b61fa35 5210d25 -- tests` prints nothing. No existing test was modified or deleted. Four files were added: `tests/test_native_erf.py` (16 tests), `tests/test_gelu_provenance.py` (9 tests), `tests/bench_native_erf.py`, `tests/bench_gelu_paired.py` (the two benchmark files hold no collected tests). The candidate suite has 25 more tests than the baseline suite (764 against 739); none are missing.

## 3. Full-suite results

All three runs use fresh checkouts and fresh venvs with identical pins: numpy 2.4.6, scipy 1.17.1, mpmath 1.4.1, pytest 9.2.0, Python 3.11.12.

| Run | Commit | Passed | Skipped | Failed | Errors | Total | Wall time | Final log line |
|---|---|---|---|---|---|---|---|---|
| baseline | `b61fa35` | 630 | 109 | 0 | 0 | 739 | 695.6 s | `630 passed, 109 skipped in 695.64s (0:11:35)` |
| candidate | `5210d25` | 654 | 109 | **1** | 0 | 764 | 667.4 s | `1 failed, 654 passed, 109 skipped in 668.07s (0:11:08)` |
| serial | `5210d25` | 655 | 109 | 0 | 0 | 764 | 473.6 s | `655 passed, 109 skipped in 473.59s (0:07:53)` |

SHA-256 of `suite.xml`: baseline `5b0f23007a41e952c1a9e2d9b05edf10eff8b50f64977f2b425b8488137497de`, candidate `c808fac2f009bef15bd76c9a006d37d2b116c409251632c5ce0ef736d93bf2a8`, serial `b8b973e5dce6a133fc38cae0eafe165ff23c75e63d64bd6a56076f263680ef4e`.

### Candidate failure (reported as observed)

`tests/custodian_v2/test_review_r3.py::test_floor_wait_overshoot_is_small` failed in the candidate run: `assert 0.0039017080259509396 < 0.003`. The largest wait overshoot was 3.90 ms against a 3 ms limit. This test exists unchanged in the baseline, where it passed. The serial rerun of the same commit passed it. The candidate and baseline suites ran at overlapping times, and the independent exhaustive runs overlapped them. Whether other work ran during the serial run is not recorded. No cause is claimed. The passing rerun does not erase the failing run.

### Skips (109 in every run, identical sets)

| Reason | Count |
|---|---|
| Secret generator not present on this machine | 68 |
| Device test: set `REK_GPU=1` to run on the assigned GPU | 27 |
| Could not import `torch` | 8 |
| Needs torch, triton and a local CUDA device | 3 |
| No real secrets | 2 |
| Custodian root not given by `REK_CUSTODIAN_V2_HOME` | 1 |

No skip concerns GELU CPU code. Skipped tests were not run and nothing is claimed about them.

### Earlier results and compatibility history

| Run | Failed | Passed | Skipped | Errors | Source |
|---|---|---|---|---|---|
| Initial environment failures | 39 | 550 | 109 | 57 | controller-verified line `39 failed 550 passed 109 skipped 57 errors` in archived local Claude task output `bhh7n7tgb.output` (evidence label: `archived-claude-task-bhh7n7tgb.output`), SHA-256 `84f6f4acb7655ec4d0275e4f37a38966b933fecc8576313db84b89d97c704b0b` |
| Earlier baseline attempt | 80 | 523 | 109 | 27 | `/tmp/base_full.txt`, final line verified |
| Pre-certificate-fix run | 1 | 629 | 109 | 0 | `/tmp/new_full.txt`, final line verified; failing test `tests/verify/test_certificates.py::test_float32_certificate_covers_every_bit_pattern[gelu_exact]` |
| Old historical result | 0 | 646 | 109 | 0 | sibling `native-erf/runs/native-erf-suite.xml` (evidence label: `native-erf/runs/native-erf-suite.xml`; 755 tests, errors=0, failures=0), SHA-256 `5d8c6149a38c5ac04dafa94223238dce8b03449262e84376e1e07756aef2d188` |

- The causes of the first two rows (39 failed and 80 failed) are not established by the artifacts, and none is claimed.
- The pre-certificate-fix log names no commit. Its total is 739, the baseline size, not the 764 of the candidate. The artifacts do not say which commit it ran.
- `docs/native-erf.md` records that the v1 emitted digest changed and `tests/verify/test_certificates.py` failed on the pinned digest until the certificates were regenerated. The failing test name in the log is in that file; the log itself holds no further detail.
- The old 646 passed, 109 skipped is from the native-erf suite run (755 tests), a different suite size from the 739 and 764 above. It is not comparable with 630, 654 or 655 and is used in no comparison.

## 4. Independent remeasurement

Recipe and artifacts (git-ignored, not in this commit): `runs/repro-30330/independent/`, with `scripts/` (`emit_dump.py`, `run_subject.py`, `compare.py`, `bitdiff_f32.py`, `bench_warm.py`, `bench_cold.py`, `build_report.py`), `raw/`, `certs/`, `logs/` and `independent.json` (SHA-256 `b3c76c14d85d9bea66a929663da114f8448d81cc9b437f011b229b218280be2b`). `raw/SHA256SUMS` lists hashes of every raw file and script.

Setup: two clean `git clone --no-local` checkouts at the two source commits, each with its own venv (numpy 2.4.6, scipy 1.17.1, mpmath 1.4.1). Emitted sources were dumped, digest-checked against the table above, then exercised.

Hardware: Apple M2 Pro (arm64), 10 logical cores, 16 GiB RAM, macOS 27.0. Python 3.11.12.

### Correctness

| Check | Result |
|---|---|
| Both emitted digests reproduce; emit is deterministic | yes |
| Exhaustive float32 (all 4,294,967,296 patterns), both versions | pass; max 0.5 ulp; 0 finite-to-nonfinite; 0 NaN not propagated; counts, worst cases and inf limits equal the committed certificates (only `elapsed_s` and `workers` differ) |
| Exhaustive float16 (all 65,536 patterns), both versions | pass; max 0.49997 ulp; same matches |
| Baseline vs accelerated, all 2^32 float32 patterns | 0 bit differences; 16,777,214 patterns are NaN in both |
| Comparator mutation check | planted 6,304,636 diffs were detected; unmutated chunk showed 0 |
| mpmath 60-digit reference, **sample** of about 1.1 million inputs | 0 norm failures; max 0.5 ulp; both versions |
| Accelerated with scipy hidden (fallback), same sample | 0 failures; max 0.5 ulp; bitwise equal to first run |

The only mpmath mismatch is `x = -0.0`, where IEEE gives `-0.0` and mpmath has no signed zero. It is counted separately and is not a failure.

Exclusions and distinctions:
- NaN payload bits are not compared. Only NaN-ness is compared.
- The mpmath check is a sample, not exhaustive. The exhaustive verifier uses `math.erfc` as its float64 reference, which is also the baseline routine, so its independence is partial.
- The fallback runtime was checked on samples only. No exhaustive float32 run covers it.
- Bitwise identity holds for scipy 1.17.1 and this libm only.

### Benchmark method

Both emitted sources run in one process (accelerated venv, scipy loaded). Same input per shape (float32, N(0,9), seed 20261216). 3 warm-up calls each. 60 blocks per shape. A/B order randomized per block with a seeded RNG. Each sample is the mean microseconds per call over `calls_per_block` calls, with GC disabled and `perf_counter_ns`. Outputs were bit-identical in every shape. Ratio is baseline divided by accelerated per block, then summarized. Variances are sample variances.

### Warm paired results

| Shape | Baseline median (us) | Accelerated median (us) | Paired ratio median | IQR (p25-p75) | Min-max | Ratio sample variance |
|---|---|---|---|---|---|---|
| 1x16 (2000 calls/block) | 5.979 | 4.730 | 1.258 | 1.238-1.274 | 1.122-1.633 | 0.0040 |
| 1x4096 (40 calls/block) | 224.869 | 57.225 | 3.894 | 3.827-3.982 | 3.241-4.484 | 0.0320 |
| 64x4096 (2 calls/block) | 14717.292 | 3982.729 | 3.705 | 3.657-3.767 | 3.455-3.864 | 0.0095 |

Absolute sample variances (us^2), baseline then accelerated: 1x16 0.063 and 0.033; 1x4096 41.73 and 8.60; 64x4096 48217.6 and 11620.0.

The author's `docs/native-erf.md` states 4.9x at 1x4096 and 4.1x at 64x4096. This run measured 3.89x and 3.70x. The results differ; the artifacts do not say why, and no reason is claimed.

### Cold costs (fresh `python -I` per sample, own venv, 15 repeats per shape, medians, ms)

| Shape | Version | numpy import | Emitted load | First call | Second call | Process wall |
|---|---|---|---|---|---|---|
| 1x16 | baseline | 36.6 | 0.245 | 0.039 | 0.011 | 81.4 |
| 1x16 | accelerated | 36.2 | 99.8 | 0.040 | 0.009 | 175.1 |
| 64x4096 | baseline | 36.8 | 0.250 | 15.51 | 14.79 | 113.4 |
| 64x4096 | accelerated | 37.2 | 102.4 | 4.78 | 4.37 | 189.5 |

Reading: the accelerated version adds about 100 ms to module load (scipy import). A process that makes one call is slower at both shapes (process wall 81.4 to 175.1 ms and 113.4 to 189.5 ms). At 64x4096 each call saves about 10 ms, so the load cost is recovered after roughly ten calls in one process. This break-even is arithmetic on the medians above, not a separate measurement.

## 5. Limitations

- Single machine, single session. Other CPUs, scipy builds and libm versions are not covered.
- One unrelated `python3.14` process used about one core during all independent timing. Environment snapshots recorded load averages of 6.92 before and 6.43 after. Timing carries that load.
- Exhaustive `elapsed_s` values were taken while other work ran. They are not performance evidence.
- The baseline and candidate suites overlapped in time with each other and with the independent exhaustive runs.
- The warm benchmark loads scipy in the process that also times the baseline code. The baseline does not use scipy, so the effect is believed small. It is untested.
- mpmath checks are a sample. The float32 bitwise comparison excludes NaN payloads.
- The fallback runtime has no exhaustive certificate.
- CPU only. No GPU speedup, no v2 device speedup and no extrapolation to other shapes, dtypes, machines or longer runs is claimed.
- The independent scripts and raw files are git-ignored. This report cites their hashes, not their contents.

## 6. Verdict

Scoped pass with one recorded failure. On this machine the accelerated source reproduces its exhaustive float32 and float16 certificates and equals the baseline bit for bit on all 2^32 float32 inputs (NaN payloads excluded). Warm use is faster by a median of 1.26x at 1x16, 3.89x at 1x4096 and 3.70x at 64x4096. A fresh process pays about 100 ms of import cost. The full suite gives 630 passed at baseline, 654 passed with 1 failed at the candidate, and 655 passed with 0 failed in the serial rerun.

## 7. Verify

```
tail -n 1 runs/repro-30330/{baseline,candidate,serial}/pytest.log
git diff --diff-filter=MD --name-status b61fa35 5210d25 -- tests
python3 -c "import json;d=json.load(open('results/gelu-evaluation.json'));print({k:d['tests'][k] for k in ('baseline','candidate','serial')})"
cd runs/repro-30330/independent && shasum -a 256 -c raw/SHA256SUMS
```
Re-run the suites in a clean venv with `.venv/bin/python -I -m pytest -q -rs`. The independent recipe is the `commands` list in `results/gelu-evaluation.json`.

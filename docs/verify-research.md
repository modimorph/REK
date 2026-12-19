# REK v2 track T10: formal and exhaustive numerical verification (SPEC.md §19.4)

Date: 16 Dec 2026. Knowledge cutoff of the author model: June 2026. Search window: 1 Jan 2026 to 16 Dec 2026, plus older primary sources that define each method.

## 1. Methods and the assumptions each one makes

| Method | What it proves | Real arithmetic? | IEEE ops? | Compiler transformations? | Fit for REK |
|---|---|---|---|---|---|
| Exhaustive small-domain enumeration | Exact behaviour of one compiled implementation on every input of a finite domain (all 2^16 fp16/bf16 values, all 2^32 float32 values for a unary function) | No | Uses whatever the machine executes; the result holds for that binary, library build and CPU | Covered implicitly: the tested artefact is the executed code, so nothing transfers to another compiler, library or device | Unary families (silu, gelu_exact, gelu_tanh). Not for row reductions: a width-16 float32 row has 2^512 inputs |
| Interval and affine arithmetic, symbolic Taylor forms (FPTaylor) | An upper bound on round-off error of straight-line code over an input box | The bound is on the distance to the real-valued expression | Yes: the standard model fl(a op b) = (a op b)(1+d), \|d\| <= u, plus a subnormal term | No: the analysed expression must match the executed order of operations; reassociation, FMA contraction and flush-to-zero break the bound | Row reductions (rms, layer) with width and row condition as parameters |
| SMT floating-point theory (Z3 FPA, Bitwuzla, cvc5) | Equivalence or a concrete counterexample for small expressions, bit-exact | No | Yes: exact IEEE 754-2008 semantics, chosen rounding mode | No: the solver sees the expression as written; a compiler that contracts to FMA produces a different term | Rational-op expressions only. The SMT-LIB FloatingPoint theory has +, -, *, /, fma, sqrt, rem, roundToIntegral, min, max, comparisons; it has no exp, tanh or erf, so gelu and silu cannot be stated without an approximation |

## 2. Sources (primary where possible)

Exhaustive testing of float32 functions
- RLIBM-32, Lim and Nagarakatte, PLDI 2021: correctly rounded float32 elementary functions, validated on all 2^32 inputs; reports that glibc, Intel and MetaLibm float functions are not correctly rounded for all inputs. https://arxiv.org/abs/2104.04043 (2021).
- RLibm-MultiRound, 2025: correctness for 32-bit types checked on all ~4 billion inputs under all four rounding modes; reports CORE-MATH double-rounding failures for types below 32 bits. https://arxiv.org/abs/2504.07409 (Apr 2025).
- P. Zimmermann et al., "Accuracy of Mathematical Functions", glibc 2.42 edition: "for single precision, an exhaustive search is possible for univariate functions", bivariate results are only lower bounds. https://homepages.loria.fr/PZimmermann/papers/glibc242.pdf (2025 edition; exact date not stated on the page).
- CORE-MATH (correctly rounded libm): cited by the two papers above; its own pages were not read this session (unverified).

Interval, affine and Taylor-form error bounds
- de Figueiredo and Stolfi, "Affine Arithmetic: Concepts and Applications", Numerical Algorithms 37:147-158, 2004. doi:10.1023/B:NUMA.0000049462.70970.b6. Affine forms track correlations that plain interval arithmetic loses (the dependency problem), which matters for x - mean(x).
- Solovyev, Baranowski, Briggs, Jacobsen, Rakamaric, Gopalakrishnan, "Rigorous Estimation of Floating-Point Round-Off Errors with Symbolic Taylor Expansions", FM 2015 (doi:10.1007/978-3-319-19249-9_33) and ACM TOPLAS 2018 (doi:10.1145/3230733). Emits HOL Light certificates. Code: https://github.com/soarlab/FPTaylor.
- Summation error: any summation order where each term passes through at most k additions has error <= gamma_k * sum|x_i|, gamma_k = k u / (1 - k u). Source: Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM 2002, ch. 3-4 (book not fetched this session; standard result, unverified here).
- NumPy pairwise summation: https://github.com/numpy/numpy/pull/3685 (2013). The CPU bound in this track does not rely on it; it uses the sequential worst case.

SMT floating-point theory
- SMT-LIB FloatingPoint theory, Tinelli and Brain, SMT-LIB 2.7 (2024-07-21): https://smt-lib.org/theories-FloatingPoint.shtml
- Brain, Tinelli, Rümmer, Wahl, "An Automatable Formal Semantics for IEEE-754 Floating-Point Arithmetic", ARITH 2015: https://homepage.cs.uiowa.edu/~tinelli/papers/BraEtAl-ARITH-15.pdf
- Brain, Niemetz, Preiner, Reynolds, Barrett, Tinelli, "Invertibility Conditions for Floating-Point Formulas", CAV 2019: https://cs.stanford.edu/~niemetz/publications/2019/BrainNiemetzPreinerReynoldsBarrettTinelli-CAV19.pdf
- Bitwuzla FP API (fp.fma, fp.isNormal, fp.roundToIntegral): https://bitwuzla.github.io/docs/ocaml/Bitwuzla/Once/Term/Fp/index.html

## 3. What this track built

See section 4 for numbers. Code: `src/rek/verify/`. Tests: `tests/verify/`. Certificates: `results/verify/*.json`.

- `exhaustive.py`: renders the v1 CPU source with `render_cpu(make_ir(family))`, executes its `run(x)` on every float32 bit pattern (64x4096 calls, 10 processes) and compares with an independent float64 reference written without cancellation (`x/(1+exp(-t))`, `0.5*x*erfc(-x/sqrt2)`). Worst cases are re-checked with mpmath at 120 digits.
- `normbound.py`: float32 simulations of the Triton layer-norm and RMS bodies (tree reduction over next_power_of_2(width)), an exact reference (integer sums of the float32 inputs, then mpmath), closed-form bounds, and an adversarial near-constant row sweep.
- `witness.py`: `x/sqrt(x*x+eps)` vs `x*(1/sqrt(x*x+eps))` decided by enumeration of all 2^32 float32 x, and the gelu `1+erf` vs `erfc` pair.

### Bound derivation (layer norm, float32, standard model)
Notation: u = 2^-24, k = ceil(log2 width) (tree depth), D = sqrt(var + eps), kappa = mean|x| / D, nu = var / D^2.
1. Mean: |m_hat - m| <= gamma_{k+1} * mean|x|, so in units of D the mean error is dm = gamma_{k+1} * kappa.
2. Centered value: c_hat_i = (c_i - delta)(1 + t), so |c_hat_i - c_i| / D <= e_i = dm(1+u) + u|y_i|.
3. Denominator: by Minkowski, sqrt(mean c_hat^2) lies within max e_i * D of sqrt(var). With the summation, square, divide, eps-add and sqrt roundings (gamma_{k+8}), d_hat/D lies in [L, U] with U = (1 + rho) sqrt(1 + gamma_{k+8}), L = sqrt(max(0, sqrt(nu) - rho)^2 + 1 - nu) sqrt(1 - gamma_{k+8}), rho = max e_i.
4. Output: |y_hat_i - y_i| <= (e_i / L + |y_i| max(1/L - 1, 1 - 1/U))(1 + u) + u|y_i|.

The leading term is gamma_{k+1} * kappa: the error grows with the row condition mean|x|/sqrt(var+eps), which is about |mean|/std for near-constant rows. With compensated centering (the current Triton body: a second pass removes the mean of the residuals) the mean error becomes gamma_{k+3}(kappa_c + gamma_{k+1} kappa) with kappa_c = mean|x - mean| / D <= 1, so kappa only enters multiplied by u^2. RMS norm has no subtraction: its bound is |y_i| * O(gamma_{k+2}), independent of the row.

The derivation is by hand and not machine-checked. The empirical sweep counts violations; any violation falsifies the bound.

## 4. Results

Machine: MacBook Pro M2 Pro (10 cores, shared with other tracks, load average about 200), macOS 27.0 arm64, Python 3.11.12, numpy 2.4.6, mpmath 1.3.0. No GPU.

### 4.1 Exhaustive unary certificates (all 2^32 float32 bit patterns, v1 emitted CPU source)

| Family | Wall time | Inputs with error > 0.5 ULP | > 1 ULP | Max ULP (worst input) | Max abs error | v1 CPU tolerance (2e-6, 2e-5) failures | Max normalised error |
|---|---|---|---|---|---|---|---|
| silu | 74 s | 0 | 0 | 0.5 (0x00000001, a subnormal tie) | 9.5e-7 at x = 16.68 | 0 | 0.0029 |
| gelu_tanh | 56 s | 7,915,053 | 7,646,409 | 1.68e7 (0xc1155ac1, x = -9.3347: output -0.0, true -1.97e-31) | 2.4e-7 | 0 | 0.0029 |
| gelu_exact | 145 s | 10,543,297 | 10,173,999 | 1.68e7 (0xc122c6f6, x = -10.1736: output -0.0, true -1.32e-23) | 2.4e-7 | 0 | 0.0029 |

- silu: the emitted CPU path is correctly rounded on every float32 input (relative to a float64 reference; 0 inputs above 0.5 + 1e-6 ULP).
- gelu_exact and gelu_tanh: `1 + erf(z)` and `1 + tanh(u)` cancel for negative x. Errors above 1 ULP start at x = -5.96 (gelu_exact) and x = -5.47 (gelu_tanh); at x = -8.33 (gelu_exact) and x = -7.19 (gelu_tanh) the output is already -0.0 while the true value is a normal float32 (relative error 1). The absolute error stays below 2.4e-7, so every input meets the v1 contract tolerance. Cancellation-free forms: `0.5*x*erfc(-x/sqrt2)` and `x/(1+exp(-2u))`.
- Specials, all three families: NaN propagates (16,777,214 NaN patterns), +inf -> +inf, but -inf -> NaN (the limit is -0.0). No finite input gives a non-finite output.
- Worst cases agree with mpmath at 120 digits to at least 12 significant digits.
- Also generated: all 2^16 float16 inputs (`*_float16_all.json`), same picture.

### 4.2 Row-reduction bound check (`norm_bound.json`)

Adversarial sweep: 630 near-constant rows (widths 2, 3, 16, 17, 128, 1000, 4096; centres 1, -1, 3.7, 100, 4055; relative spread 1e-7 to 1e-2; uniform, alternating and single-outlier patterns) x 4 epsilons (1e-7, 1.13e-7, 1e-5, 1e-3) = 2520 rows, 1,894,320 elements.

| Kernel | Bound violations | max(err / bound) | Rows failing v1 GPU tolerance (2e-5, 2e-4) |
|---|---|---|---|
| layer, naive two-pass float32 | 0 | 0.50 | 953, all predicted by the bound (bound > tolerance) |
| layer, compensated centering float32 (current Triton body) | 0 | 0.22 | 0 (worst bound/tolerance 0.033) |
| layer, v1 CPU (float64, final float32 cast) | 0 | 0.99 | 0 |
| rms, float32 | 0 | 0.44 | 0 (worst bound/tolerance 0.0027, no row condition) |

The v1 near-constant failure (dev case, layer norm, eps 1.13e-7, max normalised error 1.079): 3000 rows from the probe recipe (width 16, sign*(1+U(-1,1)*10^U(-4,-2))). The naive kernel fails 1466 rows (worst 17.0x the tolerance, kappa 2907, std 7.3e-5); the bound predicts all 1466. The compensated kernel fails 0 rows and its bound stays below 0.019 of the tolerance. Leading term: gamma_5 * kappa = 3.0e-7 * 2907 = 8.7e-4 against an allowed 2e-5 + 2e-4|y|. So the failure is a property of the row condition, not of a coding error, and the compensated pass removes kappa from the first-order term.

v1 CPU path, worst in-contract row (|mean| = 4096, var -> 0, eps = 1e-7, kappa = 1.3e7): the bound gives 2.95x the CPU tolerance if numpy summed sequentially (depth 4095) and 0.024x at depth 32; it certifies any reduction depth up to 1389. NumPy uses pairwise summation (PR 3685), whose depth is far below 1389, but that depth was not measured here: the CPU certificate for layer norm is conditional on it.

### 4.3 Failing proof examples (`witness.json`)

- `x / sqrt(x*x + eps)` vs `x * (1 / sqrt(x*x + eps))`, width-1 row, eps = 1e-5 in float32: equal over the reals, differ on 1,240,978,496 of the 2^32 float32 inputs (28.9 %), always by 1 ULP. Witness: x = 0x3f80057f (1.000167727470398) gives 0x3f7fffac (div) vs 0x3f7fffad (rsqrt); float64 value 0.9999950017. Decided by enumeration in 51 s.
- gelu: `0.5*x*(1+erf(x/sqrt2))` vs `0.5*x*erfc(-x/sqrt2)`: x = 0xc122c6f6 (-10.1736) gives -0.0 vs -1.3234889e-23 (mpmath -1.32348890e-23).

### 4.4 SMT

Not run. z3-solver and bitwuzla were not installed in REK/.venv or the uv cache, and the MacBook is on a metered hotspot, so no package was downloaded. The rsqrt/div pair is a 2-op rational expression that SMT-LIB FloatingPoint can state directly (`fp.div`, `fp.mul`, `fp.sqrt`); for one variable the 2^32 enumeration above is already a complete decision procedure. SMT becomes necessary for two or more float32 variables (2^64 inputs and up).

## 5. Limitations

- Every certificate holds for this machine, this numpy and libm build and the recorded emitted-source digest. It says nothing about the Triton path, other CPUs or other libraries.
- The reference is float64 (treated as exact). Where it cancels it was replaced by an erfc or exp form and spot-checked with mpmath, but it is not itself proven.
- The float32 kernels in 4.2 are numpy simulations of the Triton bodies (tree reduction, no FMA contraction, no flush-to-zero). The real GPU reduction order and FMA use were not checked. The pre-fix Triton layer-norm source is not in git history; the naive two-pass model is an assumption.
- The bounds are derived by hand, not machine-checked (no FPTaylor or HOL proof). The sweep tests them; it does not prove them.
- Pre-registration (§19.4 second paragraph: independent challenge set, sample counts, stopping rules) is out of scope for this track.

## 6. Reproduce

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests/verify -q
PYTHONPATH=src .venv/bin/python -m rek.verify.exhaustive --domain float32_all --workers 10
PYTHONPATH=src .venv/bin/python -m rek.verify.witness
PYTHONPATH=src .venv/bin/python -m rek.verify.normbound
```

## 6. T10b: cancellation-free gelu (16 Dec 2026)

New emissions use `0.5*x*erfc(-x/sqrt2)` (gelu_exact, `math.erfc` through `np.frompyfunc`; Triton `libdevice.erfc`) and `x/(1+exp(-2u))` with the sign split (gelu_tanh). Infinities map to `inf` and `-0.0`. Sealed v1 bundles are unchanged.

| family | max ULP before | worst input before | inputs > 1 ULP before | max ULP after | worst input after | inputs > 1 ULP after | v1 tolerance failures |
|---|---|---|---|---|---|---|---|
| gelu_tanh | 1.68e7 | 0xc1155ac1 | 7,915,053 | 0.5 | 0x00000001 | 0 | 0 |
| gelu_exact | 1.68e7 | 0xc122c6f6 | 10,543,297 | 0.5 | 0x00000001 | 0 | 0 |

Certificates in `results/verify/` are regenerated for the new source (the T10 numbers stay in git history, commit 0bcc92b). `-inf` now gives `-0.0` on CPU and GPU.

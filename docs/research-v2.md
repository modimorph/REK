# REK v2 research note: primary sources for row-wise float32 recovery

Date: 16 Dec 2026. Sources read this day at the pinned commits below. "Unverified" marks claims not checked against a source or a run.
Local experiment: `/tmp/rek-research/exp/variants.py` (numpy 2.5.5, float32, 64x256 rows, seed 0). Results are quoted as "Run".

## 1. Fused residual + RMSNorm in real libraries

- vLLM, commit `8bbca5e` (2026-12-16), [vllm/ir/ops/layernorm.py](https://github.com/vllm-project/vllm/blob/8bbca5e11191454609db31314878ebbd1bf6c61f/vllm/ir/ops/layernorm.py): the native reference moved out of `layernorm.py` into `ir.ops`. `fused_add_rms_norm(x, x_residual, weight, eps)` computes `s = float32(x) + float32(r)`, `residual = s.to(orig_dtype)`, `out = s * rsqrt(mean(s^2) + eps)`, then `* weight`. It returns `(out, residual)`. It is registered with `allow_inplace=True`; `RMSNorm.forward_native` calls `.maybe_inplace`.
- vLLM CUDA, [csrc/layernorm_kernels.cu](https://github.com/vllm-project/vllm/blob/8bbca5e11191454609db31314878ebbd1bf6c61f/csrc/layernorm_kernels.cu) lines 182-215: in-place. `residual[i] <- input[i] + residual[i]` (add in `scalar_t`), `input[i] <- x * rsqrtf(variance / hidden_size + epsilon) * w`. Variance accumulates in float32 through a CUB block reduce. So eps sits inside the root, and the sum of squares is divided by n before eps is added.
- vLLM `GemmaRMSNorm` ([layernorm.py](https://github.com/vllm-project/vllm/blob/8bbca5e11191454609db31314878ebbd1bf6c61f/vllm/model_executor/layers/layernorm.py) lines 142-212): weight starts at zeros; it passes `weight.float() + 1.0` to the same op. Same op, different weight form.
- Liger-Kernel, commit `b7d2917` (2026-12-15), PyPI 0.8.6, [ops/rms_norm.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/rms_norm.py) lines 100-150: `y = x * rsqrt(sum(x^2)/n + eps) * (offset + w)`. `casting_mode`: `llama` = rstd in fp32, multiply in input dtype; `gemma` = all fp32, cast at end; `none` = input dtype. Fused add ([ops/fused_add_rms_norm.py](https://github.com/linkedin/Liger-Kernel/blob/b7d2917956cfdd0a5a047c472506cecc9f61b86b/src/liger_kernel/ops/fused_add_rms_norm.py) lines 79-120, 407): `S = X + R`, returns `(Y, S)`. `in_place` only affects the backward (dY reuse).
- NVIDIA apex, commit `dd26d1c` (2026-12-08), [fused_layer_norm.py](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/normalization/fused_layer_norm.py) lines 22-35 (`manual_rms_norm`): variance in fp32, `input * rsqrt(variance + eps)`, then `weight * input`. Returns `out` only; no residual.
- TransformerEngine, commit `b13a744` (2026-12-16), [pytorch/module/rmsnorm.py](https://github.com/NVIDIA/TransformerEngine/blob/b13a7448d58ea3baa1a6422f6399750b862d5d61/transformer_engine/pytorch/module/rmsnorm.py) lines 24-49 (docstring): `RMS_eps(x) = sqrt(mean(x^2) + eps)`, default eps 1e-5; `zero_centered_gamma=True` gives `* (1 + gamma)`. Kernel not read: unverified beyond the docstring.
- HF transformers, commit `1d95f4f` (2026-12-15): [LlamaRMSNorm](https://github.com/huggingface/transformers/blob/1d95f4f02a6d2dbfbbe5373b8af2325449259d3a/src/transformers/models/llama/modeling_llama.py) lines 53-67: fp32, `x * rsqrt(mean(x^2) + eps)`, cast to input dtype, then `weight *`. [GemmaRMSNorm](https://github.com/huggingface/transformers/blob/1d95f4f02a6d2dbfbbe5373b8af2325449259d3a/src/transformers/models/gemma/modeling_gemma.py) lines 64-78: `* (1.0 + weight.float())` in fp32, then cast.

| Library | Returns | eps placement | Weight form | Accum dtype |
|---|---|---|---|---|
| vLLM fused_add_rms_norm | `(out, x + r)`; CUDA writes both in place | `rsqrt(sum/n + eps)` | `w`; Gemma layer passes `1 + w` | fp32 |
| Liger rms_norm / fused_add | `y` / `(y, x + r)` | `rsqrt(sum/n + eps)` | `offset + w` (0 llama, 1 gemma) | fp32 (llama, gemma modes) |
| apex FusedRMSNorm | `out` | `rsqrt(var + eps)` | `w` | fp32 |
| TE RMSNorm | `out` | `sqrt(mean + eps)` (docstring) | `w` or `1 + w` (zero_centered_gamma) | unverified |
| HF Llama / Gemma | `out` | `rsqrt(mean + eps)` | `w` / `1 + w` | fp32 |

For float32 inputs every cast above is a no-op (from the code), so casting modes collapse to one function. Rounding order still differs (block reduce vs `mean`).

Run: at unit-scale rows the variants below pass the `torch.testing.assert_close` float32 rule (simulated as `np.allclose(rtol=1.3e-6, atol=1e-5)`; torch not installed) against `s * (1/sqrt(mean(s^2)+eps)) * w`:
- eps outside the root `s/(sqrt(ms)+eps)`: max rel 6.8e-7. Division vs rsqrt: 2.2e-7. Reversed sum order: 3.0e-7. eps 1e-5 vs 1e-6: 3.0e-6 (passes through atol 1e-5).
- `1 + w` vs `w`: max rel 1.4, clearly distinct.
- At row scale |x| ~ 1e-4, eps inside vs outside: max rel 10.1. Only tiny-magnitude probes separate eps variants.

What we reuse: the vLLM native op as the reference semantics for `(out, residual)`, with `residual = x + r` (post-add) and eps inside the root; the `w` and `1 + w` forms as two named templates.

## 2. Bounded enumeration, observational equivalence, e-graphs, float safety

- TRANSIT (Udupa et al., PLDI 2013, [PDF](https://www.cis.upenn.edu/~alur/Pldi13.pdf), DOI 10.1145/2462156.2462174): enumerates expressions "of increasing sizes", pruned by "considering two expressions equivalent if they evaluate to the same values for the given concrete examples" (signature `Sig(e, ConcreteExs)`). A counterexample from the checker becomes a new concrete example (CEGIS).
- EUSolver (Alur, Radhakrishna, Udupa, TACAS 2017, [PDF](https://www.cis.upenn.edu/~alur/Tacas17.pdf)): the basic enumerative solver prunes "expressions that behave equivalently to already generated expressions"; cost "grows exponentially with the size". SyGuS problem definition: [Alur et al. 2013 PDF](https://www.cis.upenn.edu/~alur/SyGuS13.pdf) (venue FMCAD 2013: unverified, not printed in what I read).
- egg (Willsey et al., POPL 2021, [arXiv 2004.03082](https://arxiv.org/abs/2004.03082), v3 7 Nov 2020): equality saturation with "rebuilding" and "e-class analyses". Crate 0.11.0 (crates.io, updated 2025-12-04), MIT license (GitHub API).
- Herbie (Panchekha et al., PLDI 2015, [PDF](https://fpbench.cs.washington.edu/pldi15-paper.pdf)): "many real-number identities, including associativity, are false for floating-point arithmetic". It samples inputs and compares against MPFR results.
- Run: float32 `(1e8 + 1) - 1e8 = 0.0`, but `(1e8 - 1e8) + 1 = 1.0`. Real rewrites change float results.
- Consequence: float signatures cannot use exact equality. Use a tolerance-bucketed signature. That merges real-equivalent rewrites (wanted) but also merges eps-placement variants on unit-scale probes (section 1 Run): not wanted.

What we reuse: TRANSIT/EUSolver enumerate-by-size with signature pruning and counterexample probes. Canonicalization uses a small fixed rule set (commutativity, constant folding), not egg: untested whether egg pays off at <= 12 nodes.

## 3. Symbolic regression: PySR

- PySR 2.7.3 (PyPI upload 2026-11-23), Apache-2.0, Python >= 3.10, requires `juliacall` 0.9.36 (Julia runtime). Paper: Cranmer, [arXiv 2305.01582](https://arxiv.org/abs/2305.01582) (v3, 5 May 2023): backend SymbolicRegression.jl, multi-population evolutionary search with an evolve-simplify-optimize loop for constants.
- Why not here (judgement, untested on our tasks): it adds a Julia runtime; its search is stochastic with a loss-ranked Pareto front, not a complete bounded enumeration; it has no notion of row reductions over `width` or of a returned residual tuple; it cannot prove "no other program up to size k fits", which abstention needs.
- Noise model and custom loss options: not confirmed in the abstract read; unverified.

What we reuse: the idea of constant fitting inside the search loop. No code.

## 4. arXiv 2609.11356

- Exists: "Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification", Yang, Riasanovsky, Deng, Sarkar, cs.DC, submitted 10 Sep 2026 ([abs](https://arxiv.org/abs/2609.11356)).
- It reconstructs a closed library's GEMM reduction order (split-K, tree shape) black-box, so Triton GEMMs match cuBLAS bitwise. Causes named: reduction order, partial-sum precision, FMA, rounding points.
- It does not recover symbolic formulas. It does not give a method to separate real-equivalent formulas numerically; it treats them as different bit-equivalence classes.
- Relevance: only for a later "bitwise" mode. Our tolerance-based identity is a different question.

What we reuse: the list of rounding causes as the noise sources our tolerance must absorb.

## 5. Numerical verification practice

- numpy 2.5 [allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html): `rtol=1e-05, atol=1e-08`, test `|a - b| <= atol + rtol*|b|`, asymmetric in a and b.
- torch 2.15 [assert_close](https://docs.pytorch.org/docs/2.15/testing.html): float32 `rtol=1.3e-6, atol=1e-5`; float16 `1e-3, 1e-5`; bfloat16 `1.6e-2, 1e-5`; `equal_nan=False`. Same formula with `expected` as b.
- vLLM overrides fp16 tolerance for its norm ops to `atol=1e-2, rtol=2e-3` (ir/ops/layernorm.py lines 39-41, 64).
- Triton tutorial 05 layer norm, commit `957fe92` ([05-layer-norm.py](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/tutorials/05-layer-norm.py) lines 66-91): one program per row, loop over `BLOCK_SIZE`, `tl.load(..., mask=cols < N, other=0.)` cast to fp32, two passes (mean, then `tl.where(cols < N, x - mean, 0.)` squared), `rstd = 1 / tl.sqrt(var + eps)`. Width cap 64 KB per row.
- Triton tutorial 02 fused softmax, same commit: masked lanes load `other=-float('inf')` so `max` ignores them; `exp(row - max)` then `sum`.

What we reuse: torch float32 defaults as the base tolerance, scaled per op; the masked-identity rule (0 for sum/mean, -inf for max) for padded widths in our oracle harness.

## What we reuse

- Reference semantics: vLLM native `fused_add_rms_norm` (post-add residual, eps inside the root, fp32).
- Templates: `w` and `1 + w` weight forms (Gemma, Liger offset, TE zero_centered_gamma).
- Search: TRANSIT/EUSolver size-ordered enumeration with signature pruning and counterexample probes.
- Checks: `torch.testing.assert_close` float32 defaults; Triton masked-reduction identities.

## The gap (what we build)

- Tolerance-aware signatures: bucketed float32 signatures that merge real-equivalent rewrites but keep eps placement and eps value apart.
- Active probes that target known blind spots: tiny-magnitude rows (|x| ~ 1e-4 and below) for eps, constant rows for mean vs sum, sign-mixed rows for max and abs.
- Eps as a fitted constant inside a fixed template position, with a check that the fitted value is identifiable from the probes.
- Abstention when two surviving programs stay within tolerance on every probe we can afford.
- Least confident: the eps-separation scale (1e-4) comes from one seed and one width (256); untested at other widths and eps values.

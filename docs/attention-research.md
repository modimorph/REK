# Attention semantics: what differs between libraries (T8, 16 Dec 2026)

Search window: 1 Jan 2026 to 16 Dec 2026 (knowledge cutoff June 2026; `date` = Wed 16 Dec 2026 08:09 UTC). Sources were fetched on 16 Dec 2026. Lines marked "unverified" were not confirmed in a primary source this session.

## Sources

| Id | Source | Fetched | What it says |
|---|---|---|---|
| PT | PyTorch 2.15 `scaled_dot_product_attention` docs, https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html (source link `v2.15.0/torch/nn/functional.py`) | 16 Dec 2026 | Default scale `1 / math.sqrt(query.size(-1))`. Causal reference `torch.ones(L, S).tril(diagonal=0)`; for L != S "the attention masking has the form of the upper left causal bias". GQA: `key.repeat_interleave(query.size(-3)//key.size(-3), -3)`; Hq % Hkv == 0; GQA called experimental. Masked positions filled with `-inf`; the page does not state the fully masked row result. |
| PT-SS | PyTorch PR #131060 "Add a private _safe_softmax", https://android.googlesource.com/platform/external/pytorch/+/1434e0b121 | 16 Dec 2026 | Names the choice for fully masked rows: uniform attention, NaN, or zero; the PR sets those rows to zero inside SDPA's math path via `nan_to_num`. Which release first shipped it: unverified. |
| MT | PyTorch MaskedTensor safe softmax notebook, https://pytorch.org/maskedtensor/main/notebooks/safe_softmax.html | 16 Dec 2026 | Plain `torch.softmax` over an all `-inf` slice returns NaN. |
| FA | FlashAttention README, https://github.com/Dao-AILab/flash-attention | 16 Dec 2026 | Since v2.1 the causal mask is aligned to the bottom-right corner (example seqlen_q=2, seqlen_k=5: rows `1 1 1 1 0` / `1 1 1 1 1`); before v2.1 top-left. `softmax_scale` default `1 / sqrt(headdim)`. GQA/MQA: Hq divisible by Hkv; "head 0, 1, 2 of Q will attention to head 0 of K, V, and head 3, 4, 5 of Q will attention to head 1" (grouped, same as repeat_interleave). Sliding window since v2.3: query i sees keys `[i + Lk - Lq - window_size[0], i + Lk - Lq + window_size[1]]` inclusive. ALiBi since v2.4. Softcapping since v2.6 ("as used in Gemma-2 and Grok"). |
| FA-IF | `flash_attn/flash_attn_interface.py` (main), https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/flash_attn/flash_attn_interface.py | 16 Dec 2026 | "If the row of the mask is all zero, the output will be zero." `softcap=0.0  # 0.0 means deactivated`; "Anything > 0 activates softcapping". Order of scale vs softcap is in the CUDA kernel, not confirmed here (unverified). |
| G2 | Gemma 2 technical report, arXiv 2408.00118, https://arxiv.org/html/2408.00118v2 | 16 Dec 2026 (search summary) | Logit soft-capping `soft_cap * tanh(logits / soft_cap)`; 50.0 on self-attention logits, 30.0 on final logits; local layers use a 4096-token sliding window, global layers 8192. |
| XF | xFormers 0.0.37 `attn_bias.py`, https://raw.githubusercontent.com/facebookresearch/xformers/main/xformers/ops/fmha/attn_bias.py | 16 Dec 2026 | Re-exports `LowerTriangularMask` and `LowerTriangularFromBottomRightMask` from `mslk`; both alignments exist as separate classes. Docstrings not reachable this session (exact semantics unverified). |

FlashInfer was not checked this session (unverified).

## Semantic variables and where libraries differ

| Variable | Values seen | Who differs |
|---|---|---|
| Scale | `1/sqrt(d)` default (PT, FA); any float override (PT `scale`, FA `softmax_scale`); Gemma 2 uses `query_pre_attn_scalar` (value unverified) | Same default, different override names. |
| Causal alignment for Lq != Lk | Top-left (PT `is_causal`, FA before v2.1, XF `LowerTriangularMask`); bottom-right (FA >= v2.1, XF `LowerTriangularFromBottomRightMask`) | PT vs FA >= 2.1 disagree on every rectangular causal call. Equal lengths hide the difference. |
| Fully masked rows | NaN (plain softmax over `-inf`, MT); zero (FA-IF, PT-SS); uniform over all keys when the mask is a large finite negative number (follows from softmax of equal logits; no library source, derived) | Only observable when a row has no visible key: bottom-right causal with Lq > Lk, or a window. Top-left causal without a window never produces one. |
| Head mapping | Grouped `h -> h // G` (PT repeat_interleave, FA); tiled `h -> h % Hkv` (what `Tensor.repeat` produces; no library source, a common porting bug, unverified as a library default) | MHA (G = 1) and MQA (Hkv = 1) make both orders equal. |
| Sliding window | FA `(left, right)` inclusive offsets from the aligned diagonal; Gemma 2 local layers 4096 | Window offsets follow the same alignment as the causal mask in FA. "Window size W" means W keys in this repo (FA `left = W - 1`). Other libraries' off-by-one conventions: unverified. |
| Logit softcap | `c * tanh(x / c)` on scaled logits (G2, FA v2.6) | Cap after scale vs before scale: `c*tanh(s*y/c)` vs `s*c*tanh(y/c)` are the same family with `c' = s*c`, so the identifier reports `c` on the scaled logits. |
| Position bias | ALiBi `-slope * |i + Lk - Lq - j|` (FA v2.4) | Out of the T8 family; treated as a negative. |
| Precision | Inputs float32 here; FA computes in fp16/bf16 | T8 targets are float32; a reduced-precision core is out of family and must make the identifier abstain. |

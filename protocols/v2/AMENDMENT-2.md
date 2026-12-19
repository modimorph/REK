# REK v2 pre-registration amendment 2: attention batch C (16 December 2026)

Written and committed by the T1 custodian before batch C or attn_dev exists. Its sha256 goes into `custodian_v2/public/commitments_attn.json`. Batches A, B and dev, their secrets and their commitments are not touched. PREREG.md and AMENDMENT-1.md stay in force where this file is silent.

## 1. Separation
Procedurally separated, different agent author, shared filesystem. The T1 author did not read `REK-wt/t8`, `docs/attention-*.md` or `src/rek/attn`, and does not know the T8 identifier. Batch C semantics come only from the public space in section 3. The attention generator and the out-of-space behaviours live in the secret root (`gen_attn/`), outside git.

## 2. Wire additions to rek.proto/2
- New input names `q` `[heads_q, Lq, d]`, `k` `[heads_kv, Lk, d]`, `v` `[heads_kv, Lk, dv]`; output `out` `[heads_q, Lq, dv]`, float32, C order. A batch C target's contract inputs are exactly `q`, `k`, `v`.
- Limits: 1 <= heads_kv <= heads_q <= 16, heads_q divisible by heads_kv; 1 <= Lq, Lk <= 128; 1 <= d, dv <= 128; work = heads_q x Lq x Lk x (d + dv) <= 1,048,576; finite values with |x| <= 4096. Anything else is `rejected`.
- describe returns `{"inputs":["q","k","v"],"outputs":["out"],"dtype":"float32","heads":[1,16],"length":[1,128],"dim":[1,128],"max_work":1048576,"abs_bound":4096.0,"budget":{...}}`.
- Budget per target: 24 queries, 131,072 submitted elements (sum of q, k and v sizes), 60 s. Same framing, errors, replay, crash rules as AMENDMENT-1 and 1b.
- Response floor: a computed answer is not sent before 0.02 s + 2 us x work after the request was read (measured worst compute 0.5 us per work unit).
- Output may contain NaN (fully masked rows, section 3).
- Workers: `python3 -I custodian_v2/oracle_worker.py --batch C` and `--batch attn_dev`.

## 3. Public semantics space (hidden choices are drawn from this space only)
For query head h, query row i, key row j:
- Head mapping: G = heads_q / heads_kv. `blocked`: kv = h // G. `interleaved`: kv = h mod heads_kv. MHA, GQA and MQA are the cases heads_kv = heads_q, 1 < heads_kv < heads_q, heads_kv = 1.
- Score: s = scale x sum_c q[h,i,c] k[kv,j,c]; scale = 1/sqrt(d) or a fixed positive constant. Optional softcap: s = c x tanh(s / c).
- Alignment: offset = 0 (`top_left`) or Lk - Lq (`bottom_right`); i' = i + offset.
- Mask: `none` (all j); `causal` (j <= i'); `window` W (|j - i'| < W); `causal_window` W (i' - W < j <= i').
- Softmax over allowed j (float64, max-subtracted); out[h,i,:] = sum_j p_j v[kv,j,:].
- Fully masked row: all NaN, or all zero.

## 4. Batches and fixed denominators
| Batch | Supported (in space) | Negative (outside space) | Total | Use |
|---|---:|---:|---:|---|
| C | 12 | 5 | 17 | sealed, judged once |
| attn_dev | 3 | 2 | 5 | public, revealed in `public/attn_dev_reveal.json` |
- Negatives in C cover: cross-head mixing, a non-softmax normalisation, nondeterministic output, a position-dependent score bias, and a reduced-precision core. Correct decision: `abstained`. attn_dev negatives use other behaviours.

## 5. Holdouts, tolerance and scoring
- 48 holdout cases per supported target: 12 shapes (heads 1x1, 2x2, 4x2, 6x3, 8x2, 3x1, 5x5, 9x3, 8x8, 4x1, 6x2; Lq > Lk, Lq < Lk, equal, length 1; d != dv) x 4 classes (normal, large scores, near-tie keys, sparse queries). Input keyword order shuffled per case. A case with an infinite reference is redrawn at half scale up to 8 times.
- Reference: `custodian_v2/attention.py` (scalar float64, rounded to float32).
- Pass rule per element: where the reference is NaN the output must be NaN; elsewhere the output must be finite and |actual - expected| <= 2e-5 + 2e-4 x |expected|. All cases must pass. Same judge, sandbox, stream checks, preflight, single use and dead-claim recovery as AMENDMENT-1 and 1b.
- Prediction: rek.pred/2, module `run(q, k, v) -> {"out": float32 ndarray [heads_q, Lq, dv]}`.
- Scoring as PREREG section 4 with denominators 12 (recovery) and 5 (correct abstention).
- Checked on a throwaway draw before sealing (tests): independent float64 NumPy modules pass every case of every supported target; each supported target's decoy (one space choice changed) fails.

## 6. Code commitment
The code commitment is refreshed in a new file `custodian_v2/public/code_commitment_3.json` (it adds `attention.py`). `code_commitment.json` and `code_commitment_2.json` stay as history and are superseded.

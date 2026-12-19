# GELU certificate provenance

Two exact-GELU implementations exist. Each has its own certificates. See `results/verify/gelu-implementations.json`.

| | original | accelerated |
|---|---|---|
| source commit | b61fa35 | 3ba33cd |
| emitted source sha256 | 05c629a7... | a60dc9ca... |
| runtime backend | math.erfc | scipy.special.erfc (fallback math.erfc) |
| certificates | `results/verify/original/` | `results/verify/` |

Limits:
- The original certificates apply only to the original source. They are byte-identical to `git show b61fa35:results/verify/...`.
- The accelerated source falls back to `math.erfc` when scipy is missing. That is a different runtime from the one certified. Nothing transfers automatically.
- The certificate JSON does not record the backend. The accelerated backend comes from commit 3ba33cd (scipy installed during the run). This is not proven by the certificate itself.

Commands:
- Tests: `.venv/bin/python -m pytest tests/test_gelu_provenance.py`
- Paired benchmark (alternating order, per-pair seeds, every sample kept): `.venv/bin/python tests/bench_gelu_paired.py --out /tmp/gelu-paired.json`

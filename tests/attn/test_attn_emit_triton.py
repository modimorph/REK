"""Triton emitter checks: the source always parses on CPU; the device comparison runs only where CUDA, torch and triton exist."""

import ast
import importlib.util

import numpy as np
import pytest

from rek.attn.emit_triton import emit_triton_source
from rek.attn.reference import reference_attention
from rek.attn.spec import AttnSpec, tiled_map

SPECS = [
    AttnSpec(4, 2, 8, 0.35, causal="bottom_right", empty_rows="zero"),
    AttnSpec(4, 2, 8, 0.5, softcap=3.0, causal="top_left", window=3, empty_rows="nan", head_map=tiled_map(4, 2)),
    AttnSpec(2, 2, 16, 0.25, causal="bottom_right", empty_rows="uniform"),
]


@pytest.mark.parametrize("spec", SPECS)
def test_triton_source_parses(spec):
    ast.parse(emit_triton_source(spec))


def _cuda_ready():
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("triton") is None:
        return False
    import torch

    return torch.cuda.is_available()


@pytest.mark.skipif(not _cuda_ready(), reason="needs torch, triton and a local CUDA device")
@pytest.mark.parametrize("spec", SPECS)
def test_triton_kernel_matches_reference(spec, tmp_path):
    import torch

    path = tmp_path / "kernel_triton.py"
    path.write_text(emit_triton_source(spec))
    loaded = importlib.util.spec_from_file_location("kernel_triton", path)
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    rng = np.random.default_rng(9)
    for lq, lk in ((3, 70), (70, 3), (33, 33)):
        q = rng.standard_normal((spec.heads_q, lq, spec.head_dim)).astype(np.float32)
        k = rng.standard_normal((spec.heads_kv, lk, spec.head_dim)).astype(np.float32)
        v = rng.standard_normal((spec.heads_kv, lk, spec.head_dim)).astype(np.float32)
        got = module.run(*(torch.from_numpy(x).cuda() for x in (q, k, v))).cpu().numpy()
        ref = reference_attention(spec, q, k, v)
        assert np.array_equal(np.isnan(got), np.isnan(ref))
        assert np.allclose(np.nan_to_num(got), np.nan_to_num(ref), rtol=1e-4, atol=1e-5)

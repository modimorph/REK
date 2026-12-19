"""Emitted NumPy modules run standalone and match the independent reference; the public dev set and a random sweep pass."""

import importlib.util

import numpy as np
import pytest

from rek.attn.dev import run_dev, random_family_targets
from rek.attn.emit_numpy import emit_numpy_source
from rek.attn.reference import reference_attention
from rek.attn.spec import AttnSpec, tiled_map

SPECS = [
    AttnSpec(4, 2, 8, 0.35),
    AttnSpec(4, 2, 8, 0.35, causal="top_left", empty_rows="zero"),
    AttnSpec(4, 2, 8, 0.5, softcap=3.0, causal="bottom_right", empty_rows="nan"),
    AttnSpec(4, 2, 8, 0.2, causal="bottom_right", window=2, empty_rows="uniform", head_map=tiled_map(4, 2)),
    AttnSpec(3, 1, 5, 1.0, softcap=50.0, causal="top_left", window=3, empty_rows="zero"),
]


@pytest.mark.parametrize("spec", SPECS)
def test_emitted_module_is_standalone_and_matches_reference(spec, tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text(emit_numpy_source(spec))
    loaded = importlib.util.spec_from_file_location("kernel", path)
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    rng = np.random.default_rng(3)
    for lq, lk in ((1, 1), (3, 8), (8, 3), (5, 5)):
        q = rng.standard_normal((spec.heads_q, lq, spec.head_dim)).astype(np.float32) * 2
        k = rng.standard_normal((spec.heads_kv, lk, spec.head_dim)).astype(np.float32)
        v = rng.standard_normal((spec.heads_kv, lk, spec.head_dim)).astype(np.float32)
        got = module.run(q, k, v)
        ref = reference_attention(spec, q, k, v)
        assert got.dtype == np.float32
        assert np.array_equal(np.isnan(got), np.isnan(ref))
        assert np.allclose(np.nan_to_num(got), np.nan_to_num(ref), rtol=1e-5, atol=1e-6)


def test_dev_set_all_positives_right_and_all_negatives_abstain():
    summary = run_dev()
    assert summary["positives"] >= 12 and summary["negatives"] >= 4
    assert summary["positives_correct"] == summary["positives"]
    assert summary["negatives_abstained"] == summary["negatives"]
    assert summary["emitted_matches_reference"] == summary["positives"]
    assert summary["queries_max"] <= 24


def test_random_family_sweep():
    summary = run_dev(targets=random_family_targets(30, seed=5))
    assert summary["positives_correct"] == 30
    assert summary["queries_max"] <= 24

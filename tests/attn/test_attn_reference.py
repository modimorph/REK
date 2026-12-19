"""Checks the float64 scalar-loop reference against hand-written cases from the cited library semantics."""

import math

import numpy as np
import pytest

from rek.attn.reference import reference_attention
from rek.attn.spec import AttnSpec, grouped_map, tiled_map


def _visible_matrix(spec, lq, lk):
    q = np.zeros((spec.heads_q, lq, spec.head_dim))
    k = np.zeros((spec.heads_kv, lk, spec.head_dim))
    v = np.zeros((spec.heads_kv, lk, spec.head_dim))
    for j in range(lk):
        v[:, j, j] = 1.0
    w = reference_attention(spec, q, k, v)[0, :, :lk]
    return (np.nan_to_num(w, nan=0.0) > 0).astype(int)


def test_bottom_right_matches_flashattention_readme_example():
    spec = AttnSpec(1, 1, 8, 1.0, causal="bottom_right")
    assert _visible_matrix(spec, 2, 5).tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]


def test_top_left_matches_pytorch_tril():
    spec = AttnSpec(1, 1, 8, 1.0, causal="top_left")
    assert _visible_matrix(spec, 2, 5).tolist() == np.tril(np.ones((2, 5), int)).tolist()


def test_window_keeps_w_keys_ending_at_diagonal():
    spec = AttnSpec(1, 1, 8, 1.0, causal="bottom_right", window=2)
    assert _visible_matrix(spec, 3, 5).tolist() == [[0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]]


@pytest.mark.parametrize("mode,expected", [("nan", math.nan), ("zero", 0.0), ("uniform", 2.0)])
def test_empty_row_rules(mode, expected):
    spec = AttnSpec(1, 1, 4, 1.0, causal="bottom_right", empty_rows=mode)
    q = np.ones((1, 3, 4))
    k = np.ones((1, 2, 4))
    v = np.zeros((1, 2, 4))
    v[0, 0, :] = 1.0
    v[0, 1, :] = 3.0
    out = reference_attention(spec, q, k, v)
    if math.isnan(expected):
        assert np.all(np.isnan(out[0, 0]))
    else:
        assert np.allclose(out[0, 0], expected)
    assert np.all(np.isfinite(out[0, 1:]))


def test_head_maps_follow_repeat_interleave_and_tile():
    assert grouped_map(6, 2) == (0, 0, 0, 1, 1, 1)
    assert tiled_map(6, 2) == (0, 1, 0, 1, 0, 1)


def test_softcap_bounds_logits():
    spec = AttnSpec(1, 1, 1, 1.0, softcap=2.0)
    q = np.array([[[100.0]]])
    k = np.array([[[0.0], [1.0]]])
    v = np.array([[[0.0], [1.0]]])
    w1 = reference_attention(spec, q, k, v)[0, 0, 0]
    assert w1 == pytest.approx(math.exp(2 * math.tanh(50)) / (1 + math.exp(2 * math.tanh(50))), rel=1e-12)

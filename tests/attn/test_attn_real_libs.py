"""CPU checks of the real-library harness: config list, expected specs and variable scoring."""

from rek.attn.real_libs import configs, expected_spec, _score
from rek.attn.spec import AttnSpec


def test_configs_are_unique_and_cover_required_cases():
    names = [c["name"] for c in configs()]
    assert len(names) == len(set(names))
    assert any(c["gqa_flag"] and c["heads_q"] != c["heads_kv"] for c in configs())
    assert any(c["scale"] is not None for c in configs())
    assert any(c["mask"] == "bottom_right" for c in configs())
    assert any(c["dtype"] == "float16" for c in configs())


def test_expected_spec_for_gqa_causal():
    cfg = next(c for c in configs() if c["name"] == "gqa8x2_is_causal_math_f32")
    exp = expected_spec(cfg)
    assert exp["causal"] == "top_left" and exp["head_map"] == (0, 0, 0, 0, 1, 1, 1, 1)


def test_score_flags_wrong_causal():
    cfg = next(c for c in configs() if c["name"] == "is_causal_math_f32")
    exp = expected_spec(cfg)
    spec = AttnSpec(4, 4, 16, exp["scale"], causal="bottom_right")
    assert _score("causal", spec, exp, {}) == "disagree"
    assert _score("scale", spec, exp, {}) == "agree"

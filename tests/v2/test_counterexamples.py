"""Fused residual weighted RMSNorm counterexamples: nonuniform weights, zero residual, swapped inputs, epsilon inside vs outside sqrt, and real-equivalent forms that stay one class."""
import numpy as np
import pytest

from rek.v2 import search as S
from rek.v2.dev_oracle import reference
from rek.v2.solve import _classes, f64, fixed_plan

XR = ("in", "x"), ("in", "r")
H = ("add", ("in", "x"), ("in", "r"))


def rms_in(t):
    return ("mul", t, ("rsqrt", ("add", ("mean", ("square", t)), S.EPS)))


def rms_out(t):
    return ("div", t, ("add", ("sqrt", ("mean", ("square", t))), S.EPS))


def observations(tid, inputs, mutate=None, keys=("structure", "eps", "zero")):
    plan = fixed_plan(inputs)
    designs = []
    for k in keys:
        designs += plan[k] if isinstance(plan[k], list) else [plan[k]]
    obs = []
    for d in designs:
        d = {n: v.copy() for n, v in d.items()}
        if mutate:
            mutate(d)
        y = {n: v.astype(np.float64) for n, v in reference(tid, d).items()}
        obs.append(S.Obs(f64(d), y, "t"))
    return obs


def fitted(tree, epi, obs):
    return S.fit(S.Candidate(tree, epi), obs)


TID = "dev-fused-add-rms-w"
INP = ("x", "r", "w")


def test_nonuniform_weights_separate_weighted_from_unweighted():
    obs = observations(TID, INP)
    assert fitted(rms_in(H), ("w",), obs).score <= 1.0
    assert fitted(rms_in(H), ("id",), obs).score > 1.0
    assert fitted(rms_in(H), ("alpha",), obs).score > 1.0


def test_uniform_weights_leave_weight_unidentifiable():
    def ones(d):
        d["w"][:] = 1.0
    obs = observations(TID, INP, ones)
    assert fitted(rms_in(H), ("w",), obs).score <= 1.0
    assert fitted(rms_in(H), ("id",), obs).score <= 1.0


def test_zero_residual_hides_the_residual_add():
    def zero_r(d):
        d["r"][:] = 0.0
    hidden = observations(TID, INP, zero_r)
    assert fitted(rms_in(("in", "x")), ("w",), hidden).score <= 1.0
    full = observations(TID, INP)
    assert fitted(rms_in(("in", "x")), ("w",), full).score > 1.0
    assert fitted(rms_in(H), ("w",), full).score <= 1.0


@pytest.mark.parametrize("root", [("sub", ("in", "x"), ("in", "r")), ("sub", ("in", "r"), ("in", "x")), ("in", "r")])
def test_swapped_or_wrong_input_roles_fail(root):
    obs = observations(TID, INP)
    assert fitted(rms_in(root), ("w",), obs).score > 1.0


def test_norm_then_add_residual_is_not_fused_residual_norm():
    obs = observations(TID, INP)
    tree = ("add", ("mul", rms_in(("in", "x")), ("in", "w")), ("in", "r"))
    assert fitted(tree, ("id",), obs).score > 1.0


def test_residual_output_identifies_sum_only():
    obs = observations(TID, INP)
    ok = [t for t in S.roots_for(INP) if all(S.norm_err(np.broadcast_to(S.ev(t, o.inputs, 0.0, {}), o.inputs["x"].shape), o.outputs["residual"]) <= 1.0 for o in obs)]
    assert ok == [H]


def test_eps_inside_vs_outside_sqrt_needs_small_magnitudes():
    ordinary = observations(TID, INP, keys=("structure",))
    assert fitted(rms_in(H), ("w",), ordinary).score <= 1.0
    assert fitted(rms_out(H), ("w",), ordinary).score <= 1.0
    full = observations(TID, INP)
    inside = fitted(rms_in(H), ("w",), full)
    assert inside.score <= 1.0 and abs(inside.eps / 1e-5 - 1.0) < 0.01
    assert fitted(rms_out(H), ("w",), full).score > 1.0


def test_eps_outside_target_rejects_inside_candidate():
    full = observations("dev-rms-outside-w", ("x", "w"))
    out = fitted(rms_out(("in", "x")), ("w",), full)
    assert out.score <= 1.0 and abs(out.eps / 2.5e-4 - 1.0) < 0.01
    assert fitted(rms_in(("in", "x")), ("w",), full).score > 1.0


def test_real_equivalent_scaled_layernorm_is_one_class():
    obs = observations("dev-layernorm-wb", ("x", "w", "b"))
    c = ("sub", ("in", "x"), ("mean", ("in", "x")))
    plain = fitted(rms_in(c), ("w", "b"), obs)
    scaled = fitted(rms_in(("mul", c, ("c", 2.0))), ("w", "b"), obs)
    assert plain.score <= 1.0 and scaled.score <= 1.0
    assert abs(scaled.eps / (4 * plain.eps) - 1.0) < 0.01
    pool = fixed_plan(("x", "w", "b"))["pool"]
    assert len(_classes([plain, scaled], pool)) == 1
    outside = fitted(rms_out(c), ("w", "b"), obs)
    assert outside.score > 1.0

"""Regression tests for the T8 review findings: window bounds on the wire, decode and long non-causal probes, large-logit precision, random verification, and wire fault isolation."""

import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

from rek.attn.identify import identify
from rek.attn.targets import _library_attention
from rek.attn.wire import WireClient, solve_all, solve_target

HERE = Path(__file__).parent


def _bf16_nearest(x):
    a = np.asarray(x, np.float32).copy()
    b = a.view(np.uint32)
    b[...] = ((b.astype(np.uint64) + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return a.astype(np.float64)


def _attn(q, k, v, causal="none", window=None, bias=None, round_large=None):
    q, k, v = (np.asarray(x, np.float64) for x in (q, k, v))
    group = q.shape[0] // k.shape[0]
    kk, vv = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)
    lq, lk = q.shape[1], k.shape[1]
    s = np.einsum("hid,hjd->hij", q, kk) / np.sqrt(q.shape[2])
    if round_large is not None:
        s = np.where(np.abs(s) > round_large, _bf16_nearest(s), s)
    i, j = np.arange(lq)[:, None], np.arange(lk)[None, :]
    if bias is not None:
        s = s + bias(i, j)
    shift = lk - lq if causal == "bottom_right" else 0
    keep = np.ones((lq, lk), bool) if causal == "none" else j <= i + shift
    s = np.where(keep, s, -np.inf)
    with np.errstate(invalid="ignore"):
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
    return np.einsum("hij,hjd->hid", p, vv).astype(np.float32)


def test_decode_shape_is_probed():
    def decode_sees_all(q, k, v):
        return _attn(q, k, v, causal="none" if q.shape[1] == 1 else "top_left")

    r = identify(decode_sees_all, 6, 3, 16)
    assert r.status == "abstain"


def test_noncausal_bias_beyond_distance_20_is_rejected():
    def far_bias(q, k, v):
        return _attn(q, k, v, bias=lambda i, j: -5.0 * (np.abs(i - j) >= 20))

    assert identify(far_bias, 6, 3, 16).status == "abstain"


def test_bf16_rounding_of_logits_above_30_is_rejected():
    def bf16_large(q, k, v):
        return _attn(q, k, v, causal="bottom_right", round_large=30.0)

    assert identify(bf16_large, 6, 3, 16).status == "abstain"


def test_verification_seed_and_shapes_are_per_run_and_recorded():
    def plain(q, k, v):
        return _library_attention(q, k, v, scale=0.25, softcap=None, causal="bottom_right", window=None,
                                  empty="zero", mapping="grouped")

    first = identify(plain, 6, 3, 16)
    second = identify(plain, 6, 3, 16)
    assert first.status != "abstain" and second.status != "abstain"
    assert first.classes["verify"]["seed"] != second.classes["verify"]["seed"]
    assert first.classes["verify"]["shapes"][0][0] == 1
    assert len(first.classes["verify"]["shapes"]) >= 4


def _fake_cmd(targets):
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(HERE / 'fake_attn_worker.py'))} {shlex.quote(json.dumps(targets))}"


BASE = {"align": "top_left", "grouping": "blocked", "mask": "none", "masked": "nan", "scale": "rsqrt_d",
        "softcap": None, "window": None}


def test_wire_topleft_window_100_is_not_identified_as_no_window(tmp_path):
    targets = {"tlw100": dict(BASE, mask="causal_window", window=100, masked="zero")}
    rec = solve_all(_fake_cmd(targets), tmp_path)[0]
    assert not (rec["status"] == "identified" and "window=None" in rec["expression"])
    if rec["status"] == "identified":
        assert "window=100" in rec["expression"]


def _faulty_cmd(mode, at):
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(HERE / 'faulty_attn_worker.py'))} {mode} {at}"


@pytest.mark.parametrize("at", [4, 10])
@pytest.mark.parametrize("mode", ["hang", "huge_len", "bad_json", "wrong_request_id", "corrupt_body",
                                  "missing_outputs", "shape_mismatch"])
def test_wire_fault_fails_only_that_target(tmp_path, mode, at):
    kwargs = {"read_timeout": 2.0} if mode in ("hang", "huge_len") else {}
    summary = solve_all(_faulty_cmd(mode, at), tmp_path, **kwargs)
    by_id = {s["target_id"]: s for s in summary}
    assert by_id["bad"]["status"] == "abstained"
    assert by_id["good"]["status"] == "identified", by_id["good"]["reason"]


@pytest.mark.parametrize("target", ["good", "w1"])
def test_queries_used_matches_queries_sent(target):
    cmd = _faulty_cmd("none", 99) if target == "good" else _fake_cmd(
        {"w1": dict(BASE, mask="causal_window", window=1, align="bottom_right")})
    client = WireClient(cmd)
    sent = {"n": 0}
    original = client.query

    def counted(*args, **kwargs):
        sent["n"] += 1
        return original(*args, **kwargs)

    client.query = counted
    try:
        solved = solve_target(client, target)
    finally:
        client.close()
    assert solved["record"]["status"] == "identified"
    assert solved["record"]["queries_used"] == sent["n"]


def test_wire_grouping_that_switches_at_large_group_size_is_rejected(tmp_path):
    summary = solve_all(_faulty_cmd("group_switch", 1), tmp_path)
    by_id = {s["target_id"]: s for s in summary}
    assert by_id["bad"]["status"] == "abstained"
    assert "group size" in by_id["bad"]["reason"]
    assert by_id["good"]["status"] == "identified", by_id["good"]["reason"]


def test_wire_evidence_states_the_probed_envelope(tmp_path):
    solve_all(_faulty_cmd("none", 99), tmp_path)
    evidence = json.loads((tmp_path / "good.evidence.json").read_text())
    env = evidence["envelope"]
    assert env["mask_window"]["max_lk"] >= 64
    assert env["precision_clamp"]["max_abs_logit"] >= 200
    assert [16, 2] in env["head_map_checked"]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("effect", ["clamp", "bf16"])
def test_large_logit_effects_below_the_declared_envelope_abstain_for_every_seed(seed, effect):
    def target(q, k, v):
        q, k, v = (np.asarray(x, np.float64) for x in (q, k, v))
        s = np.einsum("hid,hjd->hij", q, np.repeat(k, 2, axis=0)) / 4.0
        if effect == "clamp":
            s = np.minimum(s, 150.0)
        else:
            s = np.where(np.abs(s) > 100, _bf16_nearest(s), s)
        lq, lk = s.shape[1], s.shape[2]
        s = np.where(np.arange(lk)[None, :] <= np.arange(lq)[:, None] + lk - lq, s, -np.inf)
        with np.errstate(invalid="ignore"):
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
        return np.einsum("hij,hjd->hid", p, np.repeat(v, 2, axis=0)).astype(np.float32)

    r = identify(target, 6, 3, 16, seed=seed)
    assert r.status == "abstain"
    assert "large magnitude" in r.reason


def test_envelope_separates_properties():
    def plain(q, k, v):
        return _library_attention(q, k, v, scale=0.25, softcap=None, causal="bottom_right", window=None,
                                  empty="zero", mapping="grouped")

    env = identify(plain, 6, 3, 16, seed=4).classes["envelope"]
    assert env["mask_window"]["max_lk"] == 8192
    assert env["scale"]["max_lk"] <= 512
    assert env["precision_clamp"]["max_abs_logit"] >= 200

"""Tests for rek.mla_profile: always-runnable CPU SDPA-algebra parity, offset-decode
and negative-control tests, deterministic paired CUDA-event harness tests, blocked CLI
JSON checks, and real CUDA/Triton GPU tests explicitly gated by REK_MLA_GPU=1."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rek import mla_device as md
from rek import mla_probe as mp
from rek import mla_profile as mprof
from rek.contracts import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT,
    EXIT_VERIFY_FAILED,
    ContractError,
    compare,
    record_digest,
)

GPU_GATED = pytest.mark.skipif(
    os.environ.get("REK_MLA_GPU") != "1",
    reason="set REK_MLA_GPU=1 to run CUDA/Triton device tests",
)


@pytest.mark.parametrize("shape_name,dims", mprof.PROFILE_SHAPES)
@pytest.mark.parametrize("mode", mprof.PROFILE_MODES)
def test_cpu_sdpa_algebra_matches_explicit_float64_and_device_eval(shape_name: str, dims: mp.Dims, mode: str) -> None:
    fx = mprof.make_profile_fixture(dims, seed=19, mode=mode)
    out_sdpa = mprof.cpu_sdpa_algebra_eval(fx, mask_policy="exact")
    out_dev = md.cpu_preprojected_eval(fx)

    assert out_sdpa.dtype == np.float32
    assert out_sdpa.shape == (fx["query_tokens"], dims.model)
    res_sdpa = compare(fx["ref_out"], out_sdpa, path="cpu")
    res_dev = compare(fx["ref_out"], out_dev, path="cpu")
    assert res_sdpa["pass"], f"{shape_name}/{mode} SDPA algebra failed cpu compare: {res_sdpa}"
    assert res_dev["pass"], f"{shape_name}/{mode} device eval failed cpu compare: {res_dev}"
    assert np.allclose(out_sdpa, out_dev, atol=2e-6, rtol=2e-5)


def test_cpu_mid_cache_single_query_and_prefix_offset_parity() -> None:
    dims = mp.Dims()
    # Mid-cache single query decode (row_offset=3, q=1 out of 7 keys)
    fx = mprof.make_profile_fixture(dims, seed=29, mode="offset_decode", row_offset=3, query_tokens=1)
    assert fx["row_offset"] == 3 and fx["query_tokens"] == 1
    out = mprof.cpu_sdpa_algebra_eval(fx, mask_policy="exact")
    assert compare(fx["ref_out"], out, path="cpu")["pass"]
    assert not compare(fx["ref_out"], mprof.cpu_sdpa_algebra_eval(fx, mask_policy="unmasked"), path="cpu")["pass"]
    assert not compare(fx["ref_out"], mprof.cpu_sdpa_algebra_eval(fx, mask_policy="top_left_causal"), path="cpu")["pass"]

    # Prefix prefill slice (row_offset=0, q=4 out of 7 keys)
    fx_pre = mprof.make_profile_fixture(dims, seed=31, mode="prefill", row_offset=0, query_tokens=4)
    assert fx_pre["row_offset"] == 0 and fx_pre["query_tokens"] == 4
    out_pre = mprof.cpu_sdpa_algebra_eval(fx_pre, mask_policy="exact")
    assert compare(fx_pre["ref_out"], out_pre, path="cpu")["pass"]
    assert not compare(fx_pre["ref_out"], mprof.cpu_sdpa_algebra_eval(fx_pre, mask_policy="unmasked"), path="cpu")["pass"]


@pytest.mark.parametrize("mode", mprof.PROFILE_MODES)
def test_cpu_negative_controls_fail_compare(mode: str) -> None:
    fx = mprof.make_profile_fixture(mp.Dims(), seed=37, mode=mode)
    negatives = [
        ("dropped_shared_key", mprof.cpu_sdpa_algebra_eval(fx, use_shared=False)),
        ("dropped_gate", mprof.cpu_sdpa_algebra_eval(fx, apply_gate=False)),
    ]
    if mode in ("prefill", "offset_decode"):
        negatives.append(("unmasked_future_leak", mprof.cpu_sdpa_algebra_eval(fx, mask_policy="unmasked")))
    if mode in ("decode", "offset_decode"):
        negatives.append(("wrong_top_left_causal", mprof.cpu_sdpa_algebra_eval(fx, mask_policy="top_left_causal")))

    for label, cand in negatives:
        res = compare(fx["ref_out"], cand, path="cpu")
        assert not res["pass"], f"negative control {label} unexpectedly passed on {mode}"
        assert res["reason"] == "numeric_mismatch"


def test_seed_determinism_pair_orders_and_malformed_inputs() -> None:
    f1 = mprof.make_profile_fixture(mp.Dims(), seed=42, mode="offset_decode")
    f2 = mprof.make_profile_fixture(mp.Dims(), seed=42, mode="offset_decode")
    f3 = mprof.make_profile_fixture(mp.Dims(), seed=43, mode="offset_decode")
    assert f1["fixture_digest"] == f2["fixture_digest"]
    assert f1["fixture_digest"] != f3["fixture_digest"]

    o1 = mprof._make_pair_orders(30, 1234)
    o2 = mprof._make_pair_orders(30, 1234)
    assert o1 == o2
    assert o1.count("AB") == 15 and o1.count("BA") == 15

    with pytest.raises(ContractError):
        mprof.make_profile_fixture(mp.Dims(), seed=-1, mode="prefill")
    with pytest.raises(ContractError):
        mprof.make_profile_fixture(mp.Dims(), seed=7, mode="bad_mode")
    with pytest.raises(ContractError):
        mprof.make_profile_fixture(mp.Dims(), seed=7, mode="offset_decode", row_offset=6, query_tokens=2)
    with pytest.raises(ContractError):
        mprof.run_profile_experiment(pairs=5)
    with pytest.raises(ContractError):
        mprof.run_profile_experiment(target_block_ms=float("nan"))
    with pytest.raises(ContractError):
        mprof.run_profile_experiment(shapes="nonexistent")
    with pytest.raises(ContractError):
        mprof.run_profile_experiment(bootstrap_samples=10)


def test_blocked_json_and_cli_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(md, "_probe_cuda_stack", lambda: (False, "cuda_device_unavailable: simulated_cpu", None, None, None))
    rep = mprof.run_profile_experiment(seed=11, pairs=10, shapes="default")
    assert rep["schema"] == mprof.SCHEMA
    assert rep["status"] == "blocked"
    assert rep["gpu_executed"] is False
    assert rep["speed_claimed"] is False
    assert rep["roofline_claimed"] is False
    assert rep["roofline_abstention"]["status"] == "abstained"
    assert len(rep["dispatch_limitations"]) >= 3
    assert rep["cases"] == []
    assert record_digest("rek.mla_profile", rep, exclude="digest") == rep["digest"]

    rc = mprof.main(["--seed", "11", "--pairs", "10", "--shapes", "default"])
    assert rc == EXIT_BACKEND_UNAVAILABLE
    cli_obj = json.loads(capsys.readouterr().out)
    assert cli_obj["status"] == "blocked"
    assert cli_obj["roofline_claimed"] is False

    bad_rc = mprof.main(["--pairs", "3"])
    assert bad_rc == EXIT_CONTRACT
    err_obj = json.loads(capsys.readouterr().out)
    assert err_obj["status"] == "error"


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.ascontiguousarray(arr, dtype=np.float32)

    def to(self, _dev: object, non_blocking: bool = False) -> "_FakeTensor":
        return self

    def contiguous(self) -> "_FakeTensor":
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


def _make_fake_cuda_stack(base_per_call_ms: float, cand_per_call_ms: float) -> tuple[Any, Any]:
    clock = {"now_ms": 0.0}

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.t = 0.0

        def record(self) -> None:
            self.t = clock["now_ms"]

        def elapsed_time(self, other: "_FakeEvent") -> float:
            return max(other.t - self.t, 1e-6)

    fake_cuda = SimpleNamespace(
        Event=_FakeEvent,
        synchronize=lambda: None,
        get_device_name=lambda _idx: "Fake RTX 4090 (Unit Test Harness)",
        get_device_capability=lambda _idx: (8, 9),
        get_device_properties=lambda _idx: SimpleNamespace(total_memory=24 * 1024**3),
        mem_get_info=lambda _idx: (20 * 1024**3, 24 * 1024**3),
    )
    fake_backends_cuda = SimpleNamespace(
        matmul=SimpleNamespace(allow_tf32=True),
        flash_sdp_enabled=lambda: True,
        mem_efficient_sdp_enabled=lambda: True,
        math_sdp_enabled=lambda: True,
        cudnn_sdp_enabled=lambda: False,
    )
    fake_backends = SimpleNamespace(cuda=fake_backends_cuda, cudnn=SimpleNamespace(allow_tf32=True))
    fake_torch = SimpleNamespace(
        __version__="2.14.1-fake",
        version=SimpleNamespace(cuda="13.2-fake"),
        device=lambda s: s,
        from_numpy=lambda arr: _FakeTensor(arr),
        cuda=fake_cuda,
        backends=fake_backends,
        _clock=clock,
        _base_ms=base_per_call_ms,
        _cand_ms=cand_per_call_ms,
    )
    fake_triton = SimpleNamespace(__version__="3.8.0-fake")
    return fake_torch, fake_triton


def test_paired_harness_end_to_end_verdict_and_failure_skip_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch, fake_triton = _make_fake_cuda_stack(base_per_call_ms=0.20, cand_per_call_ms=0.10)
    monkeypatch.setattr(md, "_probe_cuda_stack", lambda: (True, None, fake_torch, fake_triton, None))
    monkeypatch.setattr(mprof, "_query_gpu_state", lambda: {"available": True, "utilization.gpu": "0"})

    def _eval_fake(arm: str, q_lat, qs, c, ks, wuv, gate_logits, wo, row_offset, scale, corrupt: bool = False):
        fake_torch._clock["now_ms"] += fake_torch._base_ms if arm == "base" else fake_torch._cand_ms
        fx = {
            "row_offset": row_offset,
            "scale": scale,
            "tensors": {
                "q_lat": q_lat.numpy(), "qs": qs.numpy(), "c": c.numpy(), "ks": ks.numpy(),
                "wuv": wuv.numpy(), "gate_logits": gate_logits.numpy(), "wo": wo.numpy(),
            },
        }
        out = mprof.cpu_sdpa_algebra_eval(fx, use_shared=not corrupt)
        return _FakeTensor(out)

    monkeypatch.setattr(mprof, "run_sdpa_mla_cuda", lambda *a: _eval_fake("base", *a))
    monkeypatch.setattr(md, "run_triton_mla_cuda", lambda *a: _eval_fake("cand", *a))

    rep = mprof.run_profile_experiment(
        seed=7, pairs=10, warmup=2, target_block_ms=2.0, bootstrap_samples=200, shapes="default"
    )
    assert rep["status"] == "ok"
    assert rep["gpu_executed"] is True
    assert rep["roofline_claimed"] is False
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True  # restored after FP32 block
    assert fake_torch.backends.cudnn.allow_tf32 is True
    assert rep["summary"]["cases_total"] == 3 and rep["summary"]["all_passed"] is True
    assert record_digest("rek.mla_profile", rep, exclude="digest") == rep["digest"]
    for c in rep["cases"]:
        assert c["passed"] is True
        assert c["timing_skipped_reason"] is None
        assert c["paired_analysis"]["order_counts"] == {"AB": 5, "BA": 5}
        assert c["paired_analysis"]["verdict"] == "faster_in_session"
        assert pytest.approx(c["paired_analysis"]["median_ratio"], rel=1e-6) == 2.0
        assert record_digest("rek.mla_profile.case", c, exclude="case_digest") == c["case_digest"]

    # Corrupt one mode (offset_decode has row_offset > 0 and q_len > 1) and ensure timing is skipped while others continue
    def _corrupt_offset(*a):
        row_offset = a[7]
        q_len = a[0].numpy().shape[1]
        return _eval_fake("cand", *a, corrupt=(row_offset > 0 and q_len > 1))

    monkeypatch.setattr(md, "run_triton_mla_cuda", _corrupt_offset)
    rep_fail = mprof.run_profile_experiment(
        seed=7, pairs=6, warmup=1, target_block_ms=1.0, bootstrap_samples=100, shapes="default"
    )
    assert rep_fail["status"] == "failed_verification"
    assert rep_fail["summary"]["cases_passed"] == 2
    assert rep_fail["summary"]["cases_failed"] == 1
    by_mode = {c["mode"]: c for c in rep_fail["cases"]}
    assert by_mode["prefill"]["passed"] is True and by_mode["prefill"]["timing"] is not None
    assert by_mode["decode"]["passed"] is True and by_mode["decode"]["timing"] is not None
    bad = by_mode["offset_decode"]
    assert bad["passed"] is False
    assert bad["timing"] is None and bad["paired_analysis"] is None
    assert bad["timing_skipped_reason"] == "pre_timing_validation_failed"
    assert bad["failure_diagnostics"]["triton_pass"] is False

    rc_fail = mprof.main(["--seed", "7", "--pairs", "6", "--warmup", "1", "--target-block-ms", "1.0", "--bootstrap-samples", "100", "--shapes", "default"])
    assert rc_fail == EXIT_VERIFY_FAILED

    # Reverse speeds (candidate slower than baseline) -> slower_in_session; high GPU util -> contamination inconclusive
    monkeypatch.setattr(md, "run_triton_mla_cuda", lambda *a: _eval_fake("cand", *a))
    fake_torch._base_ms, fake_torch._cand_ms = 0.10, 0.25
    rep_slow = mprof.run_profile_experiment(
        seed=7, pairs=10, warmup=1, target_block_ms=1.0, bootstrap_samples=150, shapes="default"
    )
    assert rep_slow["status"] == "ok"
    assert all(c["paired_analysis"]["verdict"] == "slower_in_session" for c in rep_slow["cases"])

    fake_torch._base_ms, fake_torch._cand_ms = 0.25, 0.10
    monkeypatch.setattr(mprof, "_query_gpu_state", lambda: {"available": True, "utilization.gpu": "25"})
    rep_contam = mprof.run_profile_experiment(
        seed=7, pairs=10, warmup=1, target_block_ms=1.0, bootstrap_samples=150, shapes="default"
    )
    assert rep_contam["status"] == "ok"
    assert all(c["paired_analysis"]["verdict"] == "inconclusive" for c in rep_contam["cases"])
    assert all("contamination" in c["paired_analysis"]["flags"] for c in rep_contam["cases"])


@GPU_GATED
@pytest.mark.device
@pytest.mark.parametrize("shape_name,dims", mprof.PROFILE_SHAPES[:2])
@pytest.mark.parametrize("mode", mprof.PROFILE_MODES)
def test_gpu_sdpa_and_triton_match_float64_reference_all_modes(shape_name: str, dims: mp.Dims, mode: str) -> None:
    import torch

    assert torch.cuda.is_available(), "REK_MLA_GPU=1 set but CUDA is unavailable"
    dev = torch.device("cuda:0")
    fx = mprof.make_profile_fixture(dims, seed=53, mode=mode)
    gt = {k: torch.from_numpy(v).to(dev).contiguous() for k, v in fx["tensors"].items()}
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        args = (gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"])
        out_sdpa = mprof.run_sdpa_mla_cuda(*args)
        out_tri = md.run_triton_mla_cuda(*args)
        torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert out_sdpa.device.type == "cuda" and out_sdpa.dtype == torch.float32
    assert out_tri.device.type == "cuda" and out_tri.dtype == torch.float32
    res_sdpa = compare(fx["ref_out"], out_sdpa.detach().cpu().numpy(), path="gpu")
    res_tri = compare(fx["ref_out"], out_tri.detach().cpu().numpy(), path="gpu")
    assert res_sdpa["pass"], f"SDPA failed on {shape_name}/{mode}: {res_sdpa}"
    assert res_tri["pass"], f"Triton failed on {shape_name}/{mode}: {res_tri}"


@GPU_GATED
@pytest.mark.device
def test_gpu_sdpa_placement_guard_and_negative_controls() -> None:
    import torch

    assert torch.cuda.is_available(), "REK_MLA_GPU=1 set but CUDA is unavailable"
    dev = torch.device("cuda:0")
    fx = mprof.make_profile_fixture(mp.Dims(), seed=61, mode="offset_decode")
    gt = {k: torch.from_numpy(v).to(dev).contiguous() for k, v in fx["tensors"].items()}

    cpu_q = torch.from_numpy(fx["tensors"]["q_lat"]).contiguous()
    with pytest.raises(ContractError, match="CUDA"):
        mprof.run_sdpa_mla_cuda(
            cpu_q, gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"]
        )

    # Zeroed shared NoPE keys must fail gpu compare
    out_no_shared = mprof.run_sdpa_mla_cuda(
        gt["q_lat"], gt["qs"], gt["c"], torch.zeros_like(gt["ks"]), gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"]
    )
    # Wrong offset (0 instead of fx["row_offset"] > 0) must fail gpu compare
    out_wrong_offset = mprof.run_sdpa_mla_cuda(
        gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], 0, fx["scale"]
    )
    torch.cuda.synchronize()
    assert not compare(fx["ref_out"], out_no_shared.detach().cpu().numpy(), path="gpu")["pass"]
    assert not compare(fx["ref_out"], out_wrong_offset.detach().cpu().numpy(), path="gpu")["pass"]


@GPU_GATED
@pytest.mark.device
def test_gpu_paired_profile_run_and_roofline_abstention() -> None:
    rep = mprof.run_profile_experiment(
        seed=7, pairs=10, warmup=5, target_block_ms=1.0, bootstrap_samples=200, shapes="default"
    )
    assert rep["status"] == "ok"
    assert rep["gpu_executed"] is True
    assert rep["roofline_claimed"] is False
    assert rep["roofline_abstention"]["status"] == "abstained"
    assert len(rep["cases"]) == 3
    for c in rep["cases"]:
        assert c["passed"] is True
        assert c["paired_analysis"]["order_counts"] == {"AB": 5, "BA": 5}
        assert len(c["paired_analysis"]["ci95"]) == 2
        assert c["timing"]["distributions_us"]["baseline_sdpa"]["median_us"] > 0.0
        assert c["timing"]["distributions_us"]["candidate_triton"]["median_us"] > 0.0
        assert record_digest("rek.mla_profile.case", c, exclude="case_digest") == c["case_digest"]
    assert record_digest("rek.mla_profile", rep, exclude="digest") == rep["digest"]

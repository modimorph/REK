"""Tests for rek.mla_device: runnable CPU fixture/negative-control/blocked-JSON tests
and real CUDA/Triton device tests explicitly gated by REK_MLA_GPU=1."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rek import mla_device as md
from rek import mla_probe as mp
from rek.contracts import EXIT_BACKEND_UNAVAILABLE, EXIT_CONTRACT, ContractError, compare, record_digest

GPU_GATED = pytest.mark.skipif(
    os.environ.get("REK_MLA_GPU") != "1",
    reason="set REK_MLA_GPU=1 to run CUDA/Triton device tests",
)


@pytest.mark.parametrize("shape_name,dims", md.DEFAULT_SHAPES)
@pytest.mark.parametrize("mode", md.MODES)
def test_cpu_preprojected_fixture_matches_mla_probe_reference(shape_name: str, dims: mp.Dims, mode: str) -> None:
    fx = md.make_preprojected_fixture(dims, seed=13, mode=mode)
    out = md.cpu_preprojected_eval(fx)
    assert out.dtype == np.float32
    expected_q = dims.tokens if mode == "prefill" else 1
    assert out.shape == (expected_q, dims.model)
    res = compare(fx["ref_out"], out, path="cpu")
    assert res["pass"], f"{shape_name}/{mode} failed cpu compare: {res}"


@pytest.mark.parametrize("mode", md.MODES)
def test_cpu_numerical_negative_controls_fail_compare(mode: str) -> None:
    fx = md.make_preprojected_fixture(mp.Dims(), seed=21, mode=mode)
    no_shared = md.cpu_preprojected_eval(fx, use_shared=False)
    no_gate = md.cpu_preprojected_eval(fx, apply_gate=False)
    shifted = md.cpu_preprojected_eval(fx, causal_shift=1 if mode == "prefill" else -1)

    for label, cand in (("dropped_shared_key", no_shared), ("dropped_gate", no_gate), ("causal_shift", shifted)):
        res = compare(fx["ref_out"], cand, path="cpu")
        assert not res["pass"], f"negative control {label} unexpectedly passed on {mode}"
        assert res["reason"] == "numeric_mismatch"


def test_fixture_seed_determinism_and_input_validation() -> None:
    f1 = md.make_preprojected_fixture(mp.Dims(), seed=77, mode="prefill")
    f2 = md.make_preprojected_fixture(mp.Dims(), seed=77, mode="prefill")
    f3 = md.make_preprojected_fixture(mp.Dims(), seed=78, mode="prefill")
    assert f1["fixture_digest"] == f2["fixture_digest"]
    assert f1["fixture_digest"] != f3["fixture_digest"]

    with pytest.raises(ContractError):
        md.make_preprojected_fixture(mp.Dims(), seed=-1, mode="prefill")
    with pytest.raises(ContractError):
        md.make_preprojected_fixture(mp.Dims(), seed=7, mode="unknown")
    with pytest.raises(ContractError):
        md.make_preprojected_fixture(mp.Dims(latent=md.MAX_LATENT + 1), seed=7, mode="prefill")
    with pytest.raises(ContractError):
        md.run_device_experiment(seed=7, blocks=1)


def test_blocked_verdict_and_cli_json_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(md, "_probe_cuda_stack", lambda: (False, "cuda_device_unavailable: simulated_cpu_only", None, None, None))
    rep = md.run_device_experiment(seed=9)
    assert rep["schema"] == md.SCHEMA
    assert rep["status"] == "blocked"
    assert rep["gpu_executed"] is False
    assert rep["speed_claimed"] is False
    assert rep["device"] is None
    assert rep["bandwidth_calibration"] is None
    assert rep["cases"] == []
    assert "cuda_device_unavailable" in rep["reason"]
    assert record_digest("rek.mla_device", rep, exclude="digest") == rep["digest"]

    rc = md.main(["--seed", "9"])
    assert rc == EXIT_BACKEND_UNAVAILABLE
    cli_obj = json.loads(capsys.readouterr().out)
    assert cli_obj["status"] == "blocked"
    assert cli_obj["speed_claimed"] is False
    assert cli_obj["seed"] == 9

    bad_rc = md.main(["--seed", "-3"])
    assert bad_rc == EXIT_CONTRACT
    err_obj = json.loads(capsys.readouterr().out)
    assert err_obj["status"] == "error"


@GPU_GATED
@pytest.mark.device
@pytest.mark.parametrize("shape_name,dims", md.DEFAULT_SHAPES)
@pytest.mark.parametrize("mode", md.MODES)
def test_gpu_triton_and_torch_match_cpu_reference(shape_name: str, dims: mp.Dims, mode: str) -> None:
    import torch

    assert torch.cuda.is_available(), "REK_MLA_GPU=1 set but CUDA is unavailable"
    dev = torch.device("cuda:0")
    fx = md.make_preprojected_fixture(dims, seed=31, mode=mode)
    gt = {k: torch.from_numpy(v).to(dev).contiguous() for k, v in fx["tensors"].items()}
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        args = (gt["q_lat"], gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"])
        out_tri = md.run_triton_mla_cuda(*args)
        out_ref = md.run_torch_mla_cuda(*args)
        torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert out_tri.device.type == "cuda" and out_tri.dtype == torch.float32
    assert out_ref.device.type == "cuda" and out_ref.dtype == torch.float32
    res_tri = compare(fx["ref_out"], out_tri.detach().cpu().numpy(), path="gpu")
    res_ref = compare(fx["ref_out"], out_ref.detach().cpu().numpy(), path="gpu")
    assert res_tri["pass"], f"Triton failed on {shape_name}/{mode}: {res_tri}"
    assert res_ref["pass"], f"PyTorch CUDA failed on {shape_name}/{mode}: {res_ref}"


@GPU_GATED
@pytest.mark.device
def test_gpu_placement_guard_and_negative_control() -> None:
    import torch

    assert torch.cuda.is_available(), "REK_MLA_GPU=1 set but CUDA is unavailable"
    dev = torch.device("cuda:0")
    fx = md.make_preprojected_fixture(mp.Dims(), seed=41, mode="prefill")
    gt = {k: torch.from_numpy(v).to(dev).contiguous() for k, v in fx["tensors"].items()}

    # Placement guard: passing CPU tensor must raise ContractError
    cpu_q_lat = torch.from_numpy(fx["tensors"]["q_lat"]).contiguous()
    with pytest.raises(ContractError, match="CUDA"):
        md.run_triton_mla_cuda(
            cpu_q_lat, gt["qs"], gt["c"], gt["ks"], gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"]
        )

    # Negative control on GPU: zeroing shared NoPE keys must fail rek.contracts.compare
    bad_ks = torch.zeros_like(gt["ks"])
    out_bad = md.run_triton_mla_cuda(
        gt["q_lat"], gt["qs"], gt["c"], bad_ks, gt["wuv"], gt["gate_logits"], gt["wo"], fx["row_offset"], fx["scale"]
    )
    torch.cuda.synchronize()
    assert not compare(fx["ref_out"], out_bad.detach().cpu().numpy(), path="gpu")["pass"]


@GPU_GATED
@pytest.mark.device
def test_gpu_full_experiment_timing_and_bandwidth() -> None:
    rep = md.run_device_experiment(seed=7, warmup=5, blocks=10, reps=0)
    assert rep["status"] == "ok"
    assert rep["gpu_executed"] is True
    assert rep["device"]["device_name"]
    assert rep["bandwidth_calibration"]["measured_gb_s"] > 0.0
    assert len(rep["cases"]) == len(md.DEFAULT_SHAPES) * len(md.MODES)
    for c in rep["cases"]:
        assert c["passed"]
        assert c["triton_timing_us"]["median_us"] > 0.0
        assert c["torch_timing_us"]["median_us"] > 0.0
    assert record_digest("rek.mla_device", rep, exclude="digest") == rep["digest"]

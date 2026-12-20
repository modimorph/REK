"""Tests for tools/mla_roofline.py: runnable CPU tests for conservative FLOP modeling,
fail-closed roofline evaluation, blocked CPU behavior, and fake-CUDA graph/ncu harnesses,
plus real RTX 4090 GPU tests explicitly gated by REK_MLA_GPU=1."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import mla_roofline as mr
from rek import mla_device as md
from rek import mla_probe as mp
from rek.contracts import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT,
    EXIT_VERIFY_FAILED,
    ContractError,
    record_digest,
)

GPU_GATED = pytest.mark.skipif(
    os.environ.get("REK_MLA_GPU") != "1",
    reason="set REK_MLA_GPU=1 to run CUDA/Triton device tests",
)


def test_default_256_8head_prefill_and_conservative_flop_model() -> None:
    dims = mr.resolve_dims()
    assert dims == mp.Dims(tokens=256, model=64, heads=8, latent=64, content=16, shared=8, value=16)

    pre = mr.conservative_useful_flops(dims, row_offset=0, query_tokens=256)
    assert pre["valid_causal_pairs_per_head"] == 256 * 257 // 2
    assert pre["valid_causal_pairs_total"] == 8 * (256 * 257 // 2)
    # Exact conservative useful FLOP total: 75,776,000 dot + 1,314,816 elem = 77,090,816
    assert pre["dot_product_flops"] == 75_776_000
    assert pre["elementwise_flops"] == 1_314_816
    assert pre["total_useful_flops"] == 77_090_816
    assert "final_wo_matmul" in pre["excludes"]
    assert pre["kernel_logical_bytes_not_dram"]["is_dram_counter"] is False

    dec = mr.conservative_useful_flops(dims, row_offset=255, query_tokens=1)
    assert dec["valid_causal_pairs_per_head"] == 256
    off = mr.conservative_useful_flops(dims, row_offset=192, query_tokens=4)
    assert off["valid_causal_pairs_per_head"] == 193 + 194 + 195 + 196

    custom = mr.resolve_dims(shape="mla_synthetic_64", tokens=32, heads=4)
    assert custom.tokens == 32 and custom.heads == 4 and custom.latent == 64


def test_roofline_fails_closed_without_dram_counters_and_rejects_bad_inputs() -> None:
    res = mr.evaluate_roofline(
        useful_flops=77_090_816,
        kernel_median_us=10.0,
        empirical_fp32_tflops=75.0,
        empirical_dram_bw_gb_s=900.0,
    )
    assert res["status"] == "abstained_missing_dram_counters"
    assert res["roofline_verdict"] == "abstained"
    assert res["meets_90pct_roofline"] is False
    assert res["pct_of_empirical_roofline"] is None
    assert res["arithmetic_intensity_flops_per_byte"] is None
    assert res["dram_counters"]["provided"] is False

    # Missing calibration or timing also fails closed
    res_no_cal = mr.evaluate_roofline(
        useful_flops=77_090_816,
        kernel_median_us=None,
        empirical_fp32_tflops=75.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=1000.0,
        dram_write_bytes=1000.0,
    )
    assert res_no_cal["status"] == "abstained_missing_measurements"
    assert res_no_cal["meets_90pct_roofline"] is False

    # One-sided, zero-total, negative, or non-finite counters raise ContractError
    with pytest.raises(ContractError):
        mr.evaluate_roofline(
            useful_flops=1000, kernel_median_us=10.0, empirical_fp32_tflops=70.0,
            empirical_dram_bw_gb_s=900.0, dram_read_bytes=500.0, dram_write_bytes=None,
        )
    with pytest.raises(ContractError):
        mr.evaluate_roofline(
            useful_flops=1000, kernel_median_us=10.0, empirical_fp32_tflops=70.0,
            empirical_dram_bw_gb_s=900.0, dram_read_bytes=0.0, dram_write_bytes=0.0,
        )
    with pytest.raises(ContractError):
        mr.evaluate_roofline(
            useful_flops=1000, kernel_median_us=10.0, empirical_fp32_tflops=70.0,
            empirical_dram_bw_gb_s=900.0, dram_read_bytes=-1.0, dram_write_bytes=10.0,
        )
    with pytest.raises(ContractError):
        mr.evaluate_roofline(
            useful_flops=1000, kernel_median_us=10.0, empirical_fp32_tflops=70.0,
            empirical_dram_bw_gb_s=900.0, dram_read_bytes=float("nan"), dram_write_bytes=10.0,
        )


def test_roofline_memory_bound_compute_bound_and_timer_limited_fail_closed() -> None:
    # Memory-bound: AI = 1.0 FLOP/byte < ridge (80e12 / 900e9 = 88.89); ceiling = 0.9 TFLOP/s
    mem_ok = mr.evaluate_roofline(
        useful_flops=1_000_000_000,
        kernel_median_us=1200.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        counter_source="ncu",
        validation_passed=True,
    )
    assert mem_ok["bound_regime"] == "memory_bound"
    assert pytest.approx(mem_ok["arithmetic_intensity_flops_per_byte"], rel=1e-9) == 1.0
    assert pytest.approx(mem_ok["roofline_ceiling_tflops"], rel=1e-9) == 0.9
    assert mem_ok["pct_of_empirical_roofline"] > 90.0
    assert mem_ok["meets_90pct_roofline"] is True
    assert mem_ok["roofline_verdict"] == "ge_90pct_empirical_roofline"

    mem_below = mr.evaluate_roofline(
        useful_flops=1_000_000_000,
        kernel_median_us=1500.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        validation_passed=True,
    )
    assert mem_below["meets_90pct_roofline"] is False
    assert mem_below["roofline_verdict"] == "below_90pct_empirical_roofline"

    # Compute-bound: AI = 200 > ridge 88.89; ceiling = 80.0 TFLOP/s
    comp = mr.evaluate_roofline(
        useful_flops=200_000_000_000,
        kernel_median_us=2700.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        validation_passed=True,
    )
    assert comp["bound_regime"] == "compute_bound"
    assert pytest.approx(comp["roofline_ceiling_tflops"], rel=1e-9) == 80.0
    assert comp["meets_90pct_roofline"] is True

    # Missing or failed validation must never be interpreted as a 90% success
    missing_val = mr.evaluate_roofline(
        useful_flops=200_000_000_000,
        kernel_median_us=2700.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
    )
    assert missing_val["meets_90pct_roofline"] is False
    assert missing_val["roofline_verdict"] == "abstained_missing_or_failed_validation"

    failed_val = mr.evaluate_roofline(
        useful_flops=200_000_000_000,
        kernel_median_us=2700.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        validation_passed=False,
    )
    assert failed_val["meets_90pct_roofline"] is False
    assert failed_val["roofline_verdict"] == "abstained_missing_or_failed_validation"

    # Timer-limited blocks must fail closed even if pct >= 90 and validated
    lim = mr.evaluate_roofline(
        useful_flops=200_000_000_000,
        kernel_median_us=2700.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        timer_limited=True,
        validation_passed=True,
    )
    assert lim["meets_90pct_roofline"] is False
    assert lim["roofline_verdict"] == "inconclusive_timer_limited"

    # Exceeding 100% of empirical ceiling must NOT be treated as a 90% success
    over_100 = mr.evaluate_roofline(
        useful_flops=1_000_000_000,
        kernel_median_us=900.0,
        empirical_fp32_tflops=80.0,
        empirical_dram_bw_gb_s=900.0,
        dram_read_bytes=500_000_000.0,
        dram_write_bytes=500_000_000.0,
        validation_passed=True,
    )
    assert over_100["pct_of_empirical_roofline"] > 100.0
    assert over_100["meets_90pct_roofline"] is False
    assert over_100["roofline_verdict"] == "inconclusive_exceeds_100pct_ceiling"


def test_invalid_num_warps_rejected() -> None:
    for bad in (0, 3, 16, -4, True):
        with pytest.raises(ContractError):
            mr.run_roofline(num_warps=bad)  # type: ignore[arg-type]
    with pytest.raises(SystemExit) as exc:
        mr.parse_args(["--num-warps", "16"])
    assert exc.value.code == 2


def test_blocked_cpu_host_and_cli_contract_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(md, "_probe_cuda_stack", lambda: (False, "cuda_device_unavailable: cpu_host", None, None, None))
    rep = mr.run_roofline(seed=7)
    assert rep["status"] == "blocked"
    assert rep["gpu_executed"] is False
    assert rep["dims"]["tokens"] == 256 and rep["dims"]["heads"] == 8
    assert rep["roofline"]["meets_90pct_roofline"] is False
    assert record_digest("rek.mla_roofline", rep, exclude="digest") == rep["digest"]

    rc = mr.main(["--seed", "7"])
    assert rc == EXIT_BACKEND_UNAVAILABLE
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "blocked" and out["roofline"]["meets_90pct_roofline"] is False

    bad_rc = mr.main(["--dram-read-bytes", "1024"])
    assert bad_rc == EXIT_CONTRACT
    err = json.loads(capsys.readouterr().out)
    assert err["status"] == "error"


class _FakeCudaTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.ascontiguousarray(arr, dtype=np.float32)
        self.device = SimpleNamespace(type="cuda")
        self.dtype = np.float32
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim

    def to(self, _dev: object, non_blocking: bool = False) -> "_FakeCudaTensor":
        return self

    def contiguous(self) -> "_FakeCudaTensor":
        return self

    def is_contiguous(self) -> bool:
        return True

    def stride(self, dim: int) -> int:
        return int(self._arr.strides[dim] // self._arr.itemsize)

    def fill_(self, val: float) -> "_FakeCudaTensor":
        self._arr.fill(val)
        return self

    def copy_(self, other: "_FakeCudaTensor") -> "_FakeCudaTensor":
        self._arr[...] = other._arr
        return self

    def reshape(self, *shape: int) -> "_FakeCudaTensor":
        return _FakeCudaTensor(self._arr.reshape(*shape))

    def detach(self) -> "_FakeCudaTensor":
        return self

    def cpu(self) -> "_FakeCudaTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


def test_fake_cuda_graph_ncu_and_validation_failure_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {
        "now_ms": 0.0,
        "capturing": False,
        "matmul_calls_during_capture": 0,
        "kernel_calls": 0,
        "corrupt_kernel": False,
        "nvtx_events": [],
    }

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.t = 0.0

        def record(self) -> None:
            self.t = state["now_ms"]

        def elapsed_time(self, other: "_FakeEvent") -> float:
            return max(other.t - self.t, 1e-6)

    class _FakeStream:
        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, _other: object) -> None:
            pass

    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            return None

    class _FakeGraph:
        def __init__(self) -> None:
            self.captured: list = []

        def replay(self) -> None:
            for fn in self.captured:
                fn()

    class _GraphCtx:
        def __init__(self, g: _FakeGraph, stream: object = None) -> None:
            self.g = g

        def __enter__(self) -> None:
            state["capturing"] = True
            state["active_graph"] = self.g

        def __exit__(self, *exc: object) -> None:
            state["capturing"] = False
            state["active_graph"] = None

    def _fake_matmul(a: _FakeCudaTensor, b: _FakeCudaTensor, out: _FakeCudaTensor | None = None) -> _FakeCudaTensor:
        if state["capturing"]:
            state["matmul_calls_during_capture"] += 1
        if out is not None:
            state["now_ms"] += 2.0  # 2 ms synthetic GEMM
            return out
        return _FakeCudaTensor(a._arr @ b._arr)

    def _fake_ones(n: int, dtype: object = None, device: object = None) -> _FakeCudaTensor:
        # Allocate small array for unit test speed while tracking requested element count on copy
        t = _FakeCudaTensor(np.ones(min(n, 16), dtype=np.float32))
        t.copy_ = lambda _other: (state.__setitem__("now_ms", state["now_ms"] + 0.6) or t)  # type: ignore[method-assign]
        return t

    def _fake_full(shape: tuple[int, ...], val: float, dtype: object = None, device: object = None) -> _FakeCudaTensor:
        if isinstance(shape, tuple) and len(shape) == 2 and shape[0] >= 256:
            return _FakeCudaTensor(np.full((4, 4), val, dtype=np.float32))
        return _FakeCudaTensor(np.full(shape, val, dtype=np.float32))

    def _fake_empty(shape: tuple[int, ...], dtype: object = None, device: object = None) -> _FakeCudaTensor:
        if isinstance(shape, tuple) and len(shape) == 2 and shape[0] >= 256:
            return _FakeCudaTensor(np.empty((4, 4), dtype=np.float32))
        return _FakeCudaTensor(np.empty(shape, dtype=np.float32))

    def _fake_empty_like(t: _FakeCudaTensor) -> _FakeCudaTensor:
        res = _FakeCudaTensor(np.empty_like(t._arr))
        res.copy_ = lambda _other: (state.__setitem__("now_ms", state["now_ms"] + 0.6) or res)  # type: ignore[method-assign]
        return res

    fake_cuda = SimpleNamespace(
        Event=_FakeEvent,
        Stream=_FakeStream,
        CUDAGraph=_FakeGraph,
        graph=lambda g, stream=None: _GraphCtx(g, stream),
        stream=lambda _s: _NullCtx(),
        current_stream=lambda device=None: _FakeStream(device),
        synchronize=lambda: None,
        empty_cache=lambda: None,
        get_device_name=lambda _i: "Fake RTX 4090",
        get_device_capability=lambda _i: (8, 9),
        get_device_properties=lambda _i: SimpleNamespace(total_memory=24 * 1024**3, L2_cache_size=72 * 1024**2),
        mem_get_info=lambda _i: (20 * 1024**3, 24 * 1024**3),
        nvtx=SimpleNamespace(
            range_push=lambda name: state["nvtx_events"].append(("push", name)),
            range_pop=lambda: state["nvtx_events"].append(("pop",)),
        ),
    )
    prec_box = {"val": "high"}
    fake_torch = SimpleNamespace(
        __version__="2.14.1-fake",
        version=SimpleNamespace(cuda="13.2-fake"),
        Tensor=_FakeCudaTensor,
        float32=np.float32,
        device=lambda s: s,
        from_numpy=lambda arr: _FakeCudaTensor(arr),
        ones=_fake_ones,
        full=_fake_full,
        empty=_fake_empty,
        empty_like=_fake_empty_like,
        matmul=_fake_matmul,
        cuda=fake_cuda,
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)), cudnn=SimpleNamespace(allow_tf32=True)),
        get_float32_matmul_precision=lambda: prec_box["val"],
        set_float32_matmul_precision=lambda v: prec_box.__setitem__("val", v),
    )
    fake_triton = SimpleNamespace(
        __version__="3.8.0-fake",
        next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length(),
    )

    def _run_fake_kernel(q_lat, qs, c, ks, wuv, gate_logits, out_gated, *_rest, **_kw):
        state["last_launch_kw"] = dict(_kw)
        def _exec() -> None:
            state["kernel_calls"] += 1
            state["now_ms"] += 0.05  # 50 us per kernel launch
            q_len = q_lat._arr.shape[1]
            row_offset = int(_rest[16])
            scale = float(_rest[17])
            q_a, qs_a, c_a, ks_a, wuv_a, g_a = q_lat._arr, qs._arr, c._arr, ks._arr, wuv._arr, gate_logits._arr
            scores = np.matmul(q_a, c_a.T)
            if not state["corrupt_kernel"]:
                scores = scores + np.matmul(qs_a, ks_a.T)
            scores = scores * np.float32(scale)
            mask = np.arange(c_a.shape[0])[None, :] > (np.arange(q_len)[:, None] + row_offset)
            scores = np.where(mask, np.float32(-np.inf), scores)
            p = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            p = p / np.sum(p, axis=-1, keepdims=True)
            o = np.matmul(np.matmul(p, c_a), wuv_a).transpose(1, 0, 2)
            out_gated._arr[...] = o * mp.sigmoid(g_a)

        if state["capturing"]:
            state["active_graph"].captured.append(_exec)
        else:
            _exec()

    class _FakeKernel:
        def __getitem__(self, _grid: object):
            return _run_fake_kernel

    fake_kernel = _FakeKernel()
    monkeypatch.setattr(md, "_probe_cuda_stack", lambda: (True, None, fake_torch, fake_triton, None))
    monkeypatch.setattr(md, "_get_triton_kernel", lambda _t, _tl: fake_kernel)

    # 1. Graph mode without DRAM counters -> validated, graph excludes matmul, roofline fails closed
    rep = mr.run_roofline(
        profile_mode="graph", shape="mla_probe_default", mode="prefill", seed=7,
        warmup=2, graph_launches=10, blocks=6, replays_per_block=2, copy_mb=256, gemm_n=256, cal_blocks=4, num_warps=8,
    )
    assert rep["status"] == "ok"
    assert rep["launch_meta"]["num_warps"] == 8
    assert rep["launch_meta"]["constexprs"]["BLOCK_K"] == 16
    assert state["last_launch_kw"]["num_warps"] == 8
    assert state["last_launch_kw"]["BLOCK_K"] == 16
    assert rep["validation"]["gated_compare"]["pass"] and rep["validation"]["out_compare"]["pass"]
    assert rep["graph_timing"]["graph_replay_verified"] is True
    assert state["matmul_calls_during_capture"] == 0
    assert pytest.approx(rep["graph_timing"]["timing_us"]["median_us"], rel=1e-6) == 50.0
    assert rep["calibration"]["streaming_copy"]["counted_rw_bytes_per_copy"] == 2 * 256 * 1024 * 1024
    assert rep["calibration"]["streaming_copy"]["exceeds_l2_2x"] is True
    assert rep["roofline"]["status"] == "abstained_missing_dram_counters"
    assert rep["roofline"]["meets_90pct_roofline"] is False
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True
    assert prec_box["val"] == "high"
    assert record_digest("rek.mla_roofline", rep, exclude="digest") == rep["digest"]

    # 1b. Graph mode WITH explicit external DRAM counters -> evaluates roofline cleanly
    rep_cnt = mr.run_roofline(
        profile_mode="graph", shape="mla_probe_default", mode="prefill", seed=7,
        warmup=1, graph_launches=10, blocks=4, replays_per_block=2, copy_mb=256, gemm_n=256, cal_blocks=3,
        dram_read_bytes=4096.0, dram_write_bytes=2048.0, counter_source="ncu",
    )
    assert rep_cnt["status"] == "ok"
    assert rep_cnt["roofline"]["status"] == "evaluated_with_external_dram_counters"
    assert rep_cnt["roofline"]["dram_counters"]["total_bytes"] == 6144.0

    # 2. NCU mode -> 1 validation launch + 1 target launch, skips calibration
    state["kernel_calls"] = 0
    state["nvtx_events"].clear()
    rep_ncu = mr.run_roofline(profile_mode="ncu", shape="mla_probe_default", mode="prefill", seed=7)
    assert rep_ncu["status"] == "ok"
    assert rep_ncu["calibration"] is None and rep_ncu["graph_timing"] is None
    assert rep_ncu["ncu_launch"]["total_kernel_launches"] == 2
    assert state["kernel_calls"] == 2
    assert state["nvtx_events"] == [("push", "rek_gated_mla_fused_target"), ("pop",)]

    # 3. Corrupted kernel fails validation -> skips graph timing, fails closed, exits EXIT_VERIFY_FAILED
    state["corrupt_kernel"] = True
    rep_bad = mr.run_roofline(
        profile_mode="graph", shape="mla_probe_default", mode="prefill", seed=7,
        warmup=1, graph_launches=5, blocks=4, replays_per_block=2, copy_mb=256, gemm_n=256, cal_blocks=3,
    )
    assert rep_bad["status"] == "failed_verification"
    assert rep_bad["validation"]["gated_compare"]["pass"] is False
    assert rep_bad["graph_timing"] is None
    assert rep_bad["roofline"]["meets_90pct_roofline"] is False
    rc_bad = mr.main(["--profile-mode", "graph", "--shape", "mla_probe_default", "--cal-blocks", "3", "--gemm-n", "256"])
    assert rc_bad == EXIT_VERIFY_FAILED


@GPU_GATED
@pytest.mark.device
def test_gpu_roofline_graph_mode_default_256_prefill() -> None:
    rep = mr.run_roofline(
        profile_mode="graph",
        shape="mla_synthetic_256",
        mode="prefill",
        seed=7,
        warmup=5,
        graph_launches=20,
        blocks=10,
        replays_per_block=2,
        copy_mb=256,
        gemm_n=2048,
        cal_blocks=5,
    )
    assert rep["status"] == "ok"
    assert rep["gpu_executed"] is True
    assert rep["validation"]["gated_compare"]["pass"] is True
    assert rep["validation"]["out_compare"]["pass"] is True
    assert rep["graph_timing"]["graph_replay_verified"] is True
    assert rep["graph_timing"]["timing_us"]["median_us"] > 0.0
    assert rep["calibration"]["streaming_copy"]["exceeds_l2_2x"] is True
    assert rep["calibration"]["streaming_copy"]["measured_dram_bw_gb_s"] > 0.0
    assert rep["calibration"]["fp32_no_tf32_gemm"]["measured_fp32_tflops"] > 0.0
    assert rep["roofline"]["status"] == "abstained_missing_dram_counters"
    assert rep["roofline"]["meets_90pct_roofline"] is False
    assert record_digest("rek.mla_roofline", rep, exclude="digest") == rep["digest"]


@GPU_GATED
@pytest.mark.device
def test_gpu_roofline_ncu_single_launch_mode() -> None:
    rep = mr.run_roofline(profile_mode="ncu", shape="mla_synthetic_256", mode="prefill", seed=7)
    assert rep["status"] == "ok"
    assert rep["validation"]["gated_compare"]["pass"] is True
    assert rep["validation"]["out_compare"]["pass"] is True
    assert rep["calibration"] is None and rep["graph_timing"] is None
    assert rep["ncu_launch"]["target_launches"] == 1
    assert record_digest("rek.mla_roofline", rep, exclude="digest") == rep["digest"]

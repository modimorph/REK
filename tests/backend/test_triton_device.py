"""Device tests: emitted Triton kernels run on the assigned GPU in one batched remote job and are judged on the Mac against independent float64 fixtures."""
import os
import time

import pytest

from fixture64 import make_class, reference
from rek.backends import remote_gpu
from rek.contracts import compare, make_ir
from rek.emit.triton_gpu import TRITON_FAMILIES, render_triton

pytestmark = pytest.mark.device

WIDTHS = (1, 2, 7, 33, 127, 129, 1024, 4096)
ROWS = (1, 9)
CLASSES = ("normal", "small", "near_const", "large_alt", "zeros", "constant")
EPS = {"rms": 1.3e-5, "l2": 3.1e-6, "layer": 2.2e-4, "rms_out": 7.7e-4}
WRONG_EPS = 1e-3
TINY_LAYER_EPS = 1.21e-7
DET_CASES = ["normal_w4096_r9", "near_const_w129_r9", "small_w7_r1"]

STORE_LINE = "tl.store(y_ptr + base + cols, y, mask=mask)"

CPU_RETURN = b'''"""cpu substitution probe"""
import numpy as np
import torch

KERNEL_NAME = "rek_rms_kernel"


class UnsupportedInput(ValueError):
    pass


def run(x):
    h = x.detach().cpu().numpy().astype(np.float64)
    y = h / np.sqrt((h * h).mean(axis=1, keepdims=True) + 1.3e-05)
    return torch.from_numpy(y.astype(np.float32))
'''

CPU_COPYBACK = b'''"""cpu compute copied back to the device"""
import torch

KERNEL_NAME = "rek_rms_kernel"


class UnsupportedInput(ValueError):
    pass


def run(x):
    h = x.detach().cpu()
    y = h / torch.sqrt((h * h).mean(dim=1, keepdim=True) + 1.3e-05)
    return y.to(x.device)
'''


def ir_for(family, eps=None):
    return make_ir(family, (eps or EPS[family]) if family in EPS else None)


def build_cases():
    cases = {}
    for k, kind in enumerate(CLASSES):
        for width in WIDTHS:
            for rows in ROWS:
                cases[f"{kind}_w{width}_r{rows}"] = make_class(kind, rows, width, seed=[17, k, width, rows])
    return cases


@pytest.fixture(scope="module")
def device_run():
    cases = build_cases()
    rms_src = render_triton(ir_for("rms")).decode()
    bundles = {fam: render_triton(ir_for(fam)) for fam in TRITON_FAMILIES}
    bundles["bad_tail"] = rms_src.replace(STORE_LINE, "tl.store(y_ptr + base + cols, y, mask=cols < n_cols - 1)").encode()
    bundles["bad_eps_place"] = render_triton(make_ir("rms_out", WRONG_EPS))
    bundles["bad_compile"] = rms_src.replace("tl.sum(x * x, axis=0)", "tl.sum_missing(x * x, axis=0)").encode()
    bundles["bad_syntax"] = rms_src.replace("def run(x):", "def run(x)").encode()
    bundles["cpu_return"] = CPU_RETURN
    bundles["cpu_copyback"] = CPU_COPYBACK
    bundles["layer_tiny_eps"] = render_triton(make_ir("layer", TINY_LAYER_EPS))
    assert bundles["bad_tail"] != bundles["rms"] and bundles["bad_compile"] != bundles["rms"]
    small = [c for c in cases if c.startswith("normal_")]
    subsets = {name: small for name in ("bad_tail", "bad_eps_place", "bad_compile", "bad_syntax", "cpu_return", "cpu_copyback")}
    job_id = f"devtest-{int(time.time())}-{os.getpid()}"
    outputs, evidence = remote_gpu.validate_on_gpu(job_id, bundles, cases, determinism_cases=DET_CASES, bundle_cases=subsets)
    assert evidence.get("status") == "ok", evidence.get("error")
    return cases, outputs, evidence


def test_device_identity(device_run):
    _, _, ev = device_run
    dev = ev["device"]
    assert "4090" in dev["device_name"]
    assert dev["capability"] == [8, 9]
    assert ev["job_identity"]["remote_exit_code"] == 0
    assert ev["job_identity"]["remote_pid"]


@pytest.mark.parametrize("family", TRITON_FAMILIES)
def test_family_matches_float64_fixture(device_run, family):
    cases, outputs, ev = device_run
    b = ev["bundles"][family]
    assert b["status"] == "executed", b.get("error")
    got = outputs[family]
    assert set(got) == set(cases)
    eps = EPS.get(family)
    failures = []
    for cid, x in cases.items():
        res = compare(reference(family, eps, x), got[cid], "gpu")
        if not res["pass"]:
            failures.append((cid, res.get("reason"), res.get("max_norm_error")))
    assert not failures, failures[:5]


@pytest.mark.parametrize("family", TRITON_FAMILIES)
def test_custom_dispatch_and_hygiene(device_run, family):
    b = device_run[2]["bundles"][family]
    assert b["kernel_proof"] is True and f"rek_{family}_kernel" in b["profiler_cuda_kernels"]
    assert b["placement"] == "custom"
    assert b["all_device_ok"] and b["all_input_unchanged"] and b["all_separate_storage"]
    assert b["deterministic"] is True and len(b["determinism"]) == 3
    assert all(d["repeats"] == 3 for d in b["determinism"].values())
    assert set(b["guards"].values()) == {"rejected"}, b["guards"]
    assert b["first_call_s"] > 0


def test_nan_prefill_catches_unwritten_tail(device_run):
    cases, outputs, ev = device_run
    assert ev["bundles"]["bad_tail"]["status"] == "executed"
    got = outputs["bad_tail"]
    reasons = {cid: compare(reference("rms", EPS["rms"], cases[cid]), got[cid], "gpu").get("reason") for cid in got}
    assert reasons and set(reasons.values()) == {"nonfinite_output"}


def test_wrong_epsilon_placement_fails(device_run):
    cases, outputs, ev = device_run
    assert ev["bundles"]["bad_eps_place"]["status"] == "executed"
    got = outputs["bad_eps_place"]
    results = [compare(reference("rms", WRONG_EPS, cases[c]), got[c], "gpu") for c in got if not c.startswith("normal_w1_")]
    assert results and all(r["reason"] == "numeric_mismatch" for r in results)


def test_broken_template_is_compile_error(device_run):
    bundles = device_run[2]["bundles"]
    assert bundles["bad_compile"]["status"] == "compile_error", bundles["bad_compile"]
    assert bundles["bad_syntax"]["status"] == "compile_error", bundles["bad_syntax"]
    assert device_run[1]["bad_compile"] == {} and device_run[1]["bad_syntax"] == {}


def test_cpu_substitution_detected(device_run):
    bundles = device_run[2]["bundles"]
    assert bundles["cpu_return"]["status"] == "integrity_error"
    assert bundles["cpu_return"]["error"] == "cpu_substitution_or_non_tensor_output"
    assert bundles["cpu_copyback"]["status"] == "integrity_error"
    assert bundles["cpu_copyback"]["error"] == "custom_kernel_not_observed"
    assert device_run[1]["cpu_return"] == {} and device_run[1]["cpu_copyback"] == {}


def test_layer_tiny_epsilon_near_constant_rows(device_run):
    cases, outputs, ev = device_run
    assert ev["bundles"]["layer_tiny_eps"]["status"] == "executed"
    got = outputs["layer_tiny_eps"]
    failures = []
    for cid, x in cases.items():
        res = compare(reference("layer", TINY_LAYER_EPS, x), got[cid], "gpu")
        if not res["pass"]:
            failures.append((cid, res.get("max_norm_error")))
    assert not failures, failures[:5]

"""Device test: flat-tiled elementwise kernels match float64 on odd and prime widths, 1-64 rows, large magnitudes and block tails."""
import os
import time

import numpy as np
import pytest

from fixture64 import reference
from rek.backends import remote_gpu
from rek.contracts import compare, make_ir
from rek.emit.triton_gpu import ELEMENTWISE_FAMILIES, render_triton

pytestmark = pytest.mark.device

SHAPES = ((1, 1), (1, 7), (2, 127), (3, 77), (9, 129), (5, 4093), (17, 1021), (63, 4096), (64, 4093), (64, 1), (1, 512), (1, 513), (2, 256))
SCALES = (1.0, 30.0, 1000.0)


def build_cases():
    cases = {}
    for scale in SCALES:
        for rows, width in SHAPES:
            rng = np.random.default_rng([29, rows, width, int(scale)])
            cases[f"s{int(scale)}_w{width}_r{rows}"] = (rng.standard_normal((rows, width)) * scale).astype(np.float32)
    return cases


@pytest.fixture(scope="module")
def device_run():
    cases = build_cases()
    bundles = {fam: render_triton(make_ir(fam, None)) for fam in ELEMENTWISE_FAMILIES}
    outputs, evidence = remote_gpu.validate_on_gpu(f"t9devtest-{int(time.time())}-{os.getpid()}", bundles, cases)
    assert evidence.get("status") == "ok", evidence.get("error")
    return cases, outputs, evidence


@pytest.mark.parametrize("family", ELEMENTWISE_FAMILIES)
def test_flat_kernel_matches_float64(device_run, family):
    cases, outputs, ev = device_run
    assert ev["bundles"][family]["status"] == "executed", ev["bundles"][family].get("error")
    assert ev["bundles"][family]["kernel_proof"] is True
    failures = [(cid, compare(reference(family, None, x), outputs[family][cid], "gpu").get("reason")) for cid, x in cases.items() if not compare(reference(family, None, x), outputs[family][cid], "gpu")["pass"]]
    assert set(outputs[family]) == set(cases) and not failures, failures[:5]

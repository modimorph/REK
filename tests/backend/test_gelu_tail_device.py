"""Device test: flat-tiled gelu kernels keep relative accuracy in the negative tail and return -0.0 at -inf."""
import math
import os
import time

import numpy as np
import pytest

from rek.backends import remote_gpu
from rek.contracts import make_ir
from rek.emit.triton_gpu import render_triton

pytestmark = pytest.mark.device

FAMILIES = ("gelu_exact", "gelu_tanh")
TAIL = [-10.1736, -9.3347, -9.0, -8.0, -6.0, -4.0]


def reference(family, x):
    if family == "gelu_exact":
        return 0.5 * x * math.erfc(-x / math.sqrt(2.0))
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)
    return x / (1.0 + math.exp(-2.0 * inner))


@pytest.fixture(scope="module")
def device_run():
    bundles = {fam: render_triton(make_ir(fam, None)) for fam in FAMILIES}
    merged = {"tail": np.array([TAIL + [-math.inf, math.inf]], dtype=np.float32)}
    outputs, evidence = remote_gpu.validate_on_gpu(f"t10btail-{int(time.time())}-{os.getpid()}", bundles, merged)
    assert evidence.get("status") == "ok", evidence.get("error")
    return outputs


@pytest.mark.parametrize("family", FAMILIES)
def test_tail_values_and_infinities(device_run, family):
    x = np.array(TAIL, dtype=np.float32)
    got = np.asarray(device_run[family]["tail"])[0]
    for xi, gi in zip(x, got[:-2]):
        ref = reference(family, float(xi))
        assert gi != 0.0 and abs(gi / ref - 1.0) < 1e-5, (family, float(xi), float(gi), ref)
    assert got[-2] == 0.0 and math.copysign(1.0, got[-2]) == -1.0
    assert got[-1] == math.inf

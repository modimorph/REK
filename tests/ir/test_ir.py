"""IR and serialization contract tests: canonical round trip and rejection of malformed IR."""
import math

import numpy as np
import pytest

from rek import contracts as C


def base(family="rms", eps=1.3127e-5):
    return C.make_ir(family, eps if family in C.NORM_FAMILIES else None)


def test_canonical_round_trip_is_byte_stable():
    ir = base()
    b1 = C.canonical_json(ir)
    ir2 = C.validate_ir(C.loads_strict(b1))
    assert C.canonical_json(ir2) == b1
    assert C.ir_digest(ir) == C.ir_digest(ir2)
    assert C.loads_strict(b1)["parameters"]["epsilon"] == 1.3127e-5


def test_epsilon_round_trips_exactly():
    eps = 1.0 / 3.0 * 1e-4
    ir = base(eps=eps)
    assert C.loads_strict(C.canonical_json(ir))["parameters"]["epsilon"] == eps


def test_aliases_canonicalize():
    assert C.make_ir("RMSNorm", 1e-5)["family"] == "rms"
    assert C.make_ir("swish")["family"] == "silu"


@pytest.mark.parametrize("family", ["rmsx", "", "eval(1)", "__import__('os')"])
def test_malformed_tag_rejected(family):
    ir = dict(base())
    ir["family"] = family
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)


@pytest.mark.parametrize("eps", [0.0, -1e-5, 1e-8, 2e-3, float("nan"), float("inf"), True, 1, "1e-5", None])
def test_invalid_epsilon_rejected(eps):
    ir = dict(base())
    ir["parameters"] = {"epsilon": eps}
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)


def test_epsilon_boundaries_accepted():
    assert C.make_ir("l2", C.EPS_MIN)["parameters"]["epsilon"] == C.EPS_MIN
    assert C.make_ir("l2", C.EPS_MAX)["parameters"]["epsilon"] == C.EPS_MAX


@pytest.mark.parametrize("axis", [0, 1, -2, True, -1.0])
def test_wrong_axis_rejected(axis):
    ir = dict(base())
    ir["axis"] = axis
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)


def test_unknown_parameter_rejected():
    ir = dict(base())
    ir["parameters"] = {"epsilon": 1e-5, "gain": 1.5}
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)
    act = dict(base("silu"))
    act["parameters"] = {"epsilon": 1e-5}
    with pytest.raises(C.ContractError):
        C.validate_ir(act)


def test_extra_field_and_source_injection_rejected():
    ir = dict(base())
    ir["code"] = "import os; os.system('true')"
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)
    ir = dict(base())
    ir["semantics"] = "population-row-v1; rm -rf /"
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)


def test_implicit_dtype_change_rejected():
    ir = dict(base())
    ir["output"] = {"dtype": "float16", "shape": "same"}
    with pytest.raises(C.ContractError):
        C.validate_ir(ir)


def test_duplicate_keys_and_nonfinite_json_rejected():
    with pytest.raises(C.ContractError):
        C.loads_strict(b'{"a":1,"a":2}')
    with pytest.raises(C.ContractError):
        C.loads_strict(b'{"a":NaN}')
    with pytest.raises(C.ContractError):
        C.canonical_json({"a": math.inf})


def test_framed_digest_is_unambiguous():
    assert C.framed_digest("k", [b"ab", b"c"]) != C.framed_digest("k", [b"a", b"bc"])


def test_matrix_contract():
    x = np.ones((2, 3), dtype=np.float32)
    assert C.matrix_from_bytes(C.matrix_to_bytes(x), [2, 3]).shape == (2, 3)
    for bad in (np.ones((2, 3), np.float64), np.ones((65, 2), np.float32), np.ones((1, 4097), np.float32), np.ones((2, 3, 1), np.float32), np.full((1, 2), np.nan, np.float32), np.full((1, 2), 5000, np.float32), np.ones((3, 2), np.float32).T):
        with pytest.raises(C.ContractError):
            C.validate_matrix(bad)
    with pytest.raises(C.ContractError):
        C.matrix_from_bytes(b"\x00" * 8, [1, 2], digest="0" * 64)
    with pytest.raises(C.ContractError):
        C.checked_byte_count([2 ** 62, 2 ** 62])

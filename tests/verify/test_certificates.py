"""Checks that the committed certificates under results/verify are complete, consistent and bound to the current emitted CPU source."""
import json
from pathlib import Path

import pytest

from rek.contracts import make_ir
from rek.emit.cpu import source_digest
from rek.verify.exhaustive import UNARY_FAMILIES

ROOT = Path(__file__).resolve().parents[2] / "results" / "verify"


def _load(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} not generated")
    return json.loads(path.read_text())


@pytest.mark.parametrize("family", UNARY_FAMILIES)
def test_float32_certificate_covers_every_bit_pattern(family):
    c = _load(f"exhaustive_{family}_float32_all.json")
    n = c["counts"]
    assert c["domain_size"] == 2 ** 32 == n["count"]
    assert n["finite_inputs"] + n["nan_inputs"] + len(c["inf_cases"]) == n["count"]
    assert n["nan_not_propagated"] == 0 and n["finite_to_nonfinite"] == 0
    assert n["norm_cpu_fail"] == 0
    assert c["emitted_source_sha256"] == source_digest(make_ir(family))


def test_silu_certificate_is_correctly_rounded():
    c = _load("exhaustive_silu_float32_all.json")
    assert c["counts"]["ulp_gt_half"] == 0
    assert c["worst"]["ulp"]["value"] <= 0.5


def test_norm_bound_certificate_has_no_violations():
    c = _load("norm_bound.json")
    lay, rms = c["layer"], c["rms"]
    assert lay["naive_bound_violations"] == lay["comp_bound_violations"] == lay["cpu_bound_violations"] == 0
    assert rms["bound_violations"] == 0
    assert lay["naive_gpu_fail_rows_bound_predicted"] == lay["naive_gpu_fail_rows"] > 0
    assert c["v1_failure_replay"]["compensated_fail_rows"] == 0


def test_witness_certificate_records_a_difference():
    c = _load("witness.json")
    assert c["rsqrt_vs_div"]["domain_size"] == 2 ** 32
    assert c["rsqrt_vs_div"]["differing_inputs"] > 0
    assert float(c["gelu_erf_vs_erfc"]["v1_cancelling_output"]) == 0.0
    assert float(c["gelu_erf_vs_erfc"]["emitted_output"]) == float(c["gelu_erf_vs_erfc"]["erfc_output"]) != 0.0

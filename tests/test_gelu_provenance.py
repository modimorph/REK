"""Binds the original and accelerated exact-GELU certificates to their source digests, backends, domains and counts."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from rek.contracts import make_ir
from rek.emit.cpu import render_cpu

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "results" / "verify" / "gelu-implementations.json"
ORIGINAL_COMMIT = "d771ec14727edfcc4627a5044ffade3d4464ec5b"
DOMAINS = {
    "float16_all": {"domain_size": 65536, "count": 65536, "finite_inputs": 63488, "nan_inputs": 2046},
    "float32_all": {"domain_size": 4294967296, "count": 4294967296, "finite_inputs": 4278190080, "nan_inputs": 16777214},
}
ZERO_COUNTS = ("finite_to_nonfinite", "nan_not_propagated", "norm_cpu_fail", "norm_cpu_fail_in_contract", "ulp_gt_1", "ulp_gt_half")
EXPECTED_BACKEND = {"original": "math.erfc", "accelerated": "scipy.special.erfc"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def registry() -> dict:
    return json.loads(REGISTRY.read_text())


def check_entry(name: str, entry: dict, source_sha: str, backend: str) -> None:
    if entry["emitted_source_sha256"] != source_sha:
        raise ValueError("source digest mismatch")
    if entry["runtime_backend"] != backend:
        raise ValueError("backend mismatch")
    if backend != EXPECTED_BACKEND[name]:
        raise ValueError("backend not certified for " + name)
    for domain, expected in DOMAINS.items():
        cert = entry["certificates"][domain]
        raw = (ROOT / cert["path"]).read_bytes()
        if sha(raw) != cert["sha256"]:
            raise ValueError("certificate digest mismatch")
        data = json.loads(raw)
        if data["emitted_source_sha256"] != source_sha:
            raise ValueError("certificate source mismatch")
        if data["family"] != "gelu_exact" or data["domain"] != domain:
            raise ValueError("certificate domain mismatch")
        if data["domain_size"] != expected["domain_size"]:
            raise ValueError("domain size mismatch")
        for key, value in expected.items():
            if key != "domain_size" and data["counts"][key] != value:
                raise ValueError("count mismatch " + key)
        if data["counts"]["count"] != data["domain_size"]:
            raise ValueError("domain not fully covered")
        if data["counts"]["finite_inputs"] + data["counts"]["nan_inputs"] + 2 != data["counts"]["count"]:
            raise ValueError("finite+nan+inf does not cover domain")
        for key in ZERO_COUNTS:
            if data["counts"][key] != 0:
                raise ValueError("nonzero " + key)


def original_source() -> bytes:
    old = subprocess.run(["git", "show", f"{ORIGINAL_COMMIT}:src/rek/emit/cpu.py"], cwd=ROOT, capture_output=True).stdout
    if not old:
        pytest.skip("original commit not available")
    ns: dict = {"__name__": "rek.emit._cpu_original"}
    exec(compile(old, "cpu_original.py", "exec"), ns)
    return ns["render_cpu"](make_ir("gelu_exact", None))


def accelerated_source() -> bytes:
    return render_cpu(make_ir("gelu_exact", None))


def test_registry_shape_and_limits():
    reg = registry()
    assert set(reg["implementations"]) == {"original", "accelerated"}
    text = " ".join(reg["limits"]).lower()
    assert "fallback" in text and "different runtime" in text and "no certificate transfers" in text


def test_accelerated_entry_matches_current_source_and_certificates():
    entry = registry()["implementations"]["accelerated"]
    check_entry("accelerated", entry, sha(accelerated_source()), "scipy.special.erfc")


def test_original_entry_matches_original_commit_source_and_certificates():
    entry = registry()["implementations"]["original"]
    check_entry("original", entry, sha(original_source()), "math.erfc")


def test_original_certificates_byte_identical_to_baseline_commit():
    for domain, cert in registry()["implementations"]["original"]["certificates"].items():
        git = subprocess.run(["git", "show", f"{ORIGINAL_COMMIT}:results/verify/exhaustive_gelu_exact_{domain}.json"], cwd=ROOT, capture_output=True)
        if not git.stdout:
            pytest.skip("original commit not available")
        assert (ROOT / cert["path"]).read_bytes() == git.stdout


def test_two_implementations_have_distinct_sources_and_certificates():
    impls = registry()["implementations"]
    assert impls["original"]["emitted_source_sha256"] != impls["accelerated"]["emitted_source_sha256"]
    for domain in DOMAINS:
        assert impls["original"]["certificates"][domain]["sha256"] != impls["accelerated"]["certificates"][domain]["sha256"]


def test_mismatch_rejection_cross_binding():
    impls = registry()["implementations"]
    with pytest.raises(ValueError, match="source digest"):
        check_entry("accelerated", impls["accelerated"], impls["original"]["emitted_source_sha256"], "scipy.special.erfc")
    with pytest.raises(ValueError, match="source digest"):
        check_entry("original", impls["original"], impls["accelerated"]["emitted_source_sha256"], "math.erfc")


def test_mismatch_rejection_wrong_backend():
    impls = registry()["implementations"]
    with pytest.raises(ValueError, match="backend mismatch"):
        check_entry("accelerated", impls["accelerated"], impls["accelerated"]["emitted_source_sha256"], "math.erfc")
    fallback = copy.deepcopy(impls["accelerated"])
    fallback["runtime_backend"] = "math.erfc"
    with pytest.raises(ValueError, match="backend not certified"):
        check_entry("accelerated", fallback, fallback["emitted_source_sha256"], "math.erfc")
    wrong = copy.deepcopy(impls["original"])
    wrong["runtime_backend"] = "scipy.special.erfc"
    with pytest.raises(ValueError, match="backend not certified"):
        check_entry("original", wrong, wrong["emitted_source_sha256"], "scipy.special.erfc")


def test_mismatch_rejection_tampered_certificate_digest_and_counts(tmp_path, monkeypatch):
    entry = copy.deepcopy(registry()["implementations"]["accelerated"])
    entry["certificates"]["float16_all"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="certificate digest"):
        check_entry("accelerated", entry, entry["emitted_source_sha256"], "scipy.special.erfc")
    good = registry()["implementations"]["accelerated"]
    src = ROOT / good["certificates"]["float16_all"]["path"]
    data = json.loads(src.read_text())
    data["counts"]["ulp_gt_1"] = 1
    bad = tmp_path / "bad.json"
    raw = json.dumps(data).encode()
    bad.write_bytes(raw)
    monkeypatch.setattr(__name__ + ".ROOT", tmp_path)
    entry = copy.deepcopy(good)
    entry["certificates"]["float16_all"] = {"path": "bad.json", "sha256": sha(raw)}
    with pytest.raises(ValueError, match="nonzero ulp_gt_1"):
        check_entry("accelerated", entry, entry["emitted_source_sha256"], "scipy.special.erfc")


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runtime_backends_match_registry_when_scipy_installed(tmp_path):
    pytest.importorskip("scipy.special")
    impls = registry()["implementations"]
    acc = tmp_path / "acc.py"
    acc.write_bytes(accelerated_source())
    assert load(acc, "acc_k").ERF_BACKEND == impls["accelerated"]["runtime_backend"]
    orig = tmp_path / "orig.py"
    orig.write_bytes(original_source())
    mod = load(orig, "orig_k")
    assert not hasattr(mod, "ERF_BACKEND")
    assert b"math.erfc" in orig.read_bytes() and b"scipy" not in orig.read_bytes()

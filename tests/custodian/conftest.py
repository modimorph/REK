"""Shared fixtures for custodian tests: a development challenge in a temporary directory."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custodian import challenge, manifest

CASES = [
    {"family": "rms", "params": {"epsilon": 1.3e-5}},
    {"family": "layer", "params": {"epsilon": 2.0e-6}},
    "softmax",
    "gelu_tanh",
    "reverse",
]


@pytest.fixture
def dev(tmp_path):
    private = tmp_path / "private"
    public = challenge.create_dev(private, tmp_path / "public", CASES, seed=7)
    by_case = {manifest.entry(private, tid)["case_index"]: tid for tid in public["ids"]}
    return {"private": private, "public": public, "tid": by_case, "tmp": tmp_path}

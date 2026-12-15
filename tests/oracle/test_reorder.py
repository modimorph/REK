"""Opaque ID reordering: two development challenges with the same cases and different seeds give different IDs and order but identical per-case functions."""
import numpy as np

from custodian import challenge, manifest
from rek.oracle.client import OracleClient

CASES = [
    {"family": "rms", "params": {"epsilon": 1.3e-5}},
    {"family": "layer", "params": {"epsilon": 2.0e-6}},
    "silu",
    "gelu_exact",
    {"control": "affine", "params": {"slope": 0.9, "offset": 0.4}},
    "reverse",
]


def test_reordering_preserves_function_outputs(tmp_path, env):
    root = env["root"]
    x = np.random.default_rng(5).standard_normal((4, 16)).astype(np.float32)
    outs, ids = [], []
    for seed in (1, 2):
        priv = tmp_path / f"p{seed}"
        pub = challenge.create_dev(priv, tmp_path / f"pub{seed}", CASES, seed=seed)
        by_case = {manifest.entry(priv, t)["case_index"]: t for t in pub["ids"]}
        with OracleClient(pub["worker"], cwd=root) as c:
            outs.append([c.query(by_case[i], x, f"r{i}") for i in range(len(CASES))])
        ids.append(pub["ids"])
    assert set(ids[0]).isdisjoint(ids[1])
    assert [manifest.entry(tmp_path / "p1", t)["case_index"] for t in ids[0]] != [
        manifest.entry(tmp_path / "p2", t)["case_index"] for t in ids[1]
    ]
    for a, b in zip(*outs):
        assert np.array_equal(a, b)

"""Wire adapter tests: the identifier runs end to end against a local fake rek.proto/2 worker and the emitted modules match an independent reference."""

import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest

from rek.attn.wire import WireClient, WireError, solve_all
from fake_attn_worker import reference

WORKER = Path(__file__).with_name("fake_attn_worker.py")

BASE = {"align": "top_left", "grouping": "blocked", "mask": "none", "masked": "nan", "scale": "rsqrt_d", "softcap": None, "window": None}

TARGETS = {
    "plain": dict(BASE),
    "causal_tl": dict(BASE, mask="causal", masked="zero"),
    "causal_br": dict(BASE, mask="causal", align="bottom_right"),
    "interleaved_softcap": dict(BASE, grouping="interleaved", softcap=20.0, mask="causal", masked="zero"),
    "const_scale": dict(BASE, scale=0.3),
    "causal_window": dict(BASE, mask="causal_window", window=5, align="bottom_right"),
    "sym_window": dict(BASE, mask="window", window=4, align="bottom_right"),
    "length_scale": dict(BASE, length_scale=True, mask="causal"),
}
SUPPORTED = ["plain", "causal_tl", "causal_br", "interleaved_softcap", "const_scale", "causal_window"]


def worker_cmd():
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(WORKER))} {shlex.quote(json.dumps(TARGETS))}"


def load(path):
    ns = {}
    exec(compile(Path(path).read_text(), str(path), "exec"), ns)
    return ns["run"]


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    out = tmp_path_factory.mktemp("pred")
    summary = solve_all(worker_cmd(), out)
    return out, {s["target_id"]: s for s in summary}


def test_client_list_and_describe():
    client = WireClient(worker_cmd())
    try:
        assert sorted(client.list_targets()) == sorted(TARGETS)
        assert client.describe("plain")["inputs"] == ["q", "k", "v"]
        with pytest.raises(WireError) as exc:
            client.describe("missing")
        assert exc.value.code == "rejected"
    finally:
        client.close()


@pytest.mark.parametrize("name", SUPPORTED)
def test_supported_target_is_identified_and_module_matches(solved, name):
    out, summary = solved
    rec = summary[name]
    assert rec["status"] == "identified", rec["reason"]
    assert rec["queries_used"] <= 24
    on_disk = json.loads((out / f"{name}.json").read_text())
    assert set(on_disk) == {"target_id", "status", "expression", "cpu_module", "queries_used"}
    run = load(out / on_disk["cpu_module"])
    rng = np.random.default_rng(5)
    for hq, hkv, lq, lk, d, dv in [(1, 1, 3, 7, 5, 9), (4, 2, 9, 4, 11, 3), (6, 3, 1, 12, 20, 7), (8, 2, 6, 6, 4, 4), (3, 1, 7, 2, 13, 2)]:
        q = rng.standard_normal((hq, lq, d)).astype(np.float32) * 2
        k = rng.standard_normal((hkv, lk, d)).astype(np.float32) * 2
        v = rng.standard_normal((hkv, lk, dv)).astype(np.float32)
        got = run(q, k, v)["out"]
        assert got.dtype == np.float32 and got.shape == (hq, lq, dv)
        ref = reference(TARGETS[name], q.astype(np.float64), k.astype(np.float64), v.astype(np.float64))
        assert np.array_equal(np.isnan(ref), np.isnan(got))
        ok = ~np.isnan(ref)
        assert np.all(np.abs(got[ok] - ref[ok]) <= 2e-5 + 2e-4 * np.abs(ref[ok]))


def test_negative_target_abstains(solved):
    out, summary = solved
    rec = summary["length_scale"]
    assert rec["status"] == "abstained" and rec["cpu_module"] is None and rec["expression"] is None
    assert not (out / "length_scale_cpu.py").exists()


def test_symmetric_window_is_outside_the_identifier_family(solved):
    assert solved[1]["sym_window"]["status"] == "abstained"


def test_cli_writes_predictions(tmp_path):
    import os
    import subprocess

    out = tmp_path / "p"
    root = Path(__file__).resolve().parents[2]
    res = subprocess.run([sys.executable, "-m", "rek", "attn-solve", "--worker-cmd", worker_cmd(), "--out", str(out)],
                         capture_output=True, text=True, cwd=root,
                         env={**os.environ, "PYTHONPATH": str(root / "src")})
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1])["count"] == len(TARGETS)
    assert (out / "plain.json").exists()

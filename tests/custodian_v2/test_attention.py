"""Batch C attention tests: independent float64 modules pass, decoys and one-percent constant changes fail, wire limits, negatives leave the public space, opaque files, single use and flat timing."""
import json
import os
import random
import statistics
import time

import pytest

import attention
import emit_attn
import judge
import oracle_worker
import store
import wire
from conftest import CV2, REAL_ROOT, describe
from test_judge_v2 import publish_into, write_module

PY = judge.default_python()
ATTN_WORDS = ["causal", "window", "softcap", "interleaved", "blocked", "alibi", "bf16", "mix", "noisy",
              "plus_one", "temperature", "scale", "align", "masked", "nan", "zero", "params"]


def attn_targets(root, batch, klass="supported"):
    path = os.path.join(root, "batches", batch, "secret.json")
    if not os.path.exists(path):
        pytest.skip("no attention batch in this root")
    return [t for t in store.load_secret(batch, root)["targets"] if t["class"] == klass]


def t3(rng, h, l, d, scale=1.0):
    return [[[scale * rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(l)] for _ in range(h)]


def attn_query(tid, q, k, v, rid):
    specs, chunks = [], []
    for name, val in (("q", q), ("k", k), ("v", v)):
        flat = [x for a in val for b in a for x in b]
        data = wire.f32_to_bytes(flat)
        specs.append({"name": name, "dtype": "float32", "shape": [len(val), len(val[0]), len(val[0][0])],
                      "byte_count": len(data), "sha256": wire.sha256_hex(data)})
        chunks.append(data)
    payload = b"".join(chunks)
    return {"rev": wire.REV, "op": "query", "request_id": rid, "target_id": tid, "inputs": specs, "byte_count": len(payload)}, payload


@pytest.mark.parametrize("batch", ["C", "attn_dev"])
def test_float64_modules_pass_and_decoys_fail(trial_root, tmp_path, batch):
    for t in attn_targets(trial_root, batch):
        good = judge.run_module(t, write_module(tmp_path, "g.py", emit_attn.render(t["params"])), PY, trial_root)
        assert good["pass"], (t["params"], good)
        if "decoy" in t:
            bad = judge.run_module(t, write_module(tmp_path, "d.py", emit_attn.render(t["decoy"])), PY, trial_root)
            assert not bad["pass"], t["params"]


def test_one_percent_constant_changes_fail(trial_root, tmp_path):
    for t in attn_targets(trial_root, "C"):
        for key in ("scale", "softcap"):
            val = t["params"][key]
            if isinstance(val, float):
                p = dict(t["params"], **{key: val * 1.01})
                r = judge.run_module(t, write_module(tmp_path, "m.py", emit_attn.render(p)), PY, trial_root)
                assert not r["pass"], (key, t["params"])


def test_holdouts_cover_masked_rows_and_head_layouts(trial_root):
    seen_nan = False
    for t in attn_targets(trial_root, "C"):
        cs = attention.cases(t)
        assert len(cs) == len(attention.SHAPES) * len(attention.CLASSES)
        heads = {(len(c["inputs"]["q"]), len(c["inputs"]["k"])) for c in cs}
        assert (3, 1) in heads and (4, 2) in heads and (5, 5) in heads
        seen_nan |= any(x != x for c in cs for h in c["expected"]["out"] for row in h for x in row)
    assert seen_nan


def test_worker_matches_reference_and_limits(fresh_root, monkeypatch):
    if not os.path.exists(os.path.join(fresh_root, "batches", "C", "secret.json")):
        pytest.skip("no attention batch")
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    monkeypatch.setattr(oracle_worker, "FLOOR_BASE_S", 0.0)
    monkeypatch.setattr(oracle_worker, "FLOOR_PER_ATTN_UNIT_S", 0.0)
    w = oracle_worker.Worker("C")
    t = next(t for t in w.secret["targets"] if t["class"] == "supported")
    c = oracle_worker.contract_of(t)
    assert c["inputs"] == ["q", "k", "v"] and c["outputs"] == ["out"] and c["max_work"] == attention.MAX_WORK
    rng = random.Random(2)
    q, k, v = t3(rng, 4, 6, 5), t3(rng, 2, 9, 5), t3(rng, 2, 9, 3)
    hdr, payload = attn_query(t["id"], q, k, v, "ok")
    _, raw = w.handle(hdr, payload)
    import struct
    (n,) = struct.unpack(">I", raw[:4])
    h = json.loads(raw[4:4 + n])
    assert h["outputs"][0]["shape"] == [4, 6, 3]
    got = wire.f32_from_bytes(raw[4 + n:])
    qf = [[[wire.to_f32(x) for x in r] for r in a] for a in q]
    kf = [[[wire.to_f32(x) for x in r] for r in a] for a in k]
    vf = [[[wire.to_f32(x) for x in r] for r in a] for a in v]
    ref = [x for a in attention.attend(qf, kf, vf, t["params"]) for r in a for x in r]
    assert all((a != a and b != b) or a == wire.to_f32(b) for a, b in zip(got, ref))
    bad = [
        (t3(rng, 3, 4, 5), t3(rng, 2, 4, 5), t3(rng, 2, 4, 3)),
        (t3(rng, 2, 4, 5), t3(rng, 2, 4, 6), t3(rng, 2, 4, 3)),
        (t3(rng, 16, 128, 1), t3(rng, 1, 128, 1), t3(rng, 1, 128, 128)),
    ]
    for i, (a, b, cc) in enumerate(bad):
        with pytest.raises(oracle_worker.Reply) as e:
            w.handle(*attn_query(t["id"], a, b, cc, f"bad{i}"))
        assert e.value.code == "rejected"


def test_negatives_leave_the_public_space(fresh_root, monkeypatch):
    if not os.path.exists(os.path.join(fresh_root, "batches", "C", "secret.json")):
        pytest.skip("no attention batch")
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    for batch in ("C", "attn_dev"):
        w = oracle_worker.Worker(batch)
        for t in w.secret["targets"]:
            if t["class"] != "negative":
                continue
            rng = random.Random(7)
            q, k, v = t3(rng, 4, 7, 6, 3.0), t3(rng, 2, 9, 6, 3.0), t3(rng, 2, 9, 4)
            got = oracle_worker.compute(t, {"q": q, "k": k, "v": v}, {"calls": 3, "entropy": os.urandom(16)}, w.ext)["out"]
            ref = attention.attend(q, k, v, t["params"])
            diff = max(abs(a - b) / (2e-5 + 2e-4 * abs(b)) for x, y in zip(got, ref) for r, s in zip(x, y) for a, b in zip(r, s))
            assert diff > 1.0, t["fn"]


def test_public_attention_files_are_opaque():
    p = os.path.join(CV2, "public", "batch_C.json")
    if not os.path.exists(p):
        pytest.skip("C not published")
    with open(p) as f:
        data = json.load(f)
    text = json.dumps({k: v for k, v in data.items() if k not in ("schema", "prediction_schema")}).lower()
    for word in ATTN_WORDS:
        assert word not in text, word
    with open(os.path.join(CV2, "public", "attn_dev_reveal.json")) as f:
        dev = json.load(f)
    assert not set(data["targets"]) & {t["target_id"] for t in dev["targets"]}
    if os.path.exists(os.path.join(REAL_ROOT, "batches", "C", "secret.json")):
        fns = {t.get("fn") for t in store.load_secret("C", REAL_ROOT)["targets"]} - {None}
        assert not fns & {t.get("behaviour") for t in dev["targets"]}


def test_attn_dev_judgement_and_c_single_use(fresh_root, tmp_path, monkeypatch):
    if not os.path.exists(os.path.join(fresh_root, "batches", "C", "secret.json")):
        pytest.skip("no attention batch")
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    for batch in ("attn_dev", "C"):
        pred = tmp_path / f"pred_{batch}"
        pred.mkdir()
        for t in store.load_secret(batch, fresh_root)["targets"]:
            p = {"target_id": t["id"], "queries_used": 0, "status": "abstained", "expression": None, "cpu_module": None}
            if t["class"] == "supported":
                (pred / f"m_{t['id']}.py").write_text(emit_attn.render(t["params"]))
                p.update({"status": "identified", "expression": "attention", "cpu_module": f"m_{t['id']}.py"})
            (pred / f"{t['id']}.json").write_text(json.dumps(p))
        out = str(tmp_path / f"res_{batch}.json")
        assert judge.main(["--batch", batch, "--predictions", str(pred), "--out", out, "--public-dir", pub]) == 0
        with open(out) as f:
            s = json.load(f)["summary"]
        assert s["recovery"] == 1.0 and s["correct_abstention"] == 1.0 and s["false_accepts"] == 0
    assert judge.main(["--batch", "C", "--predictions", str(tmp_path / "pred_C"), "--out", str(tmp_path / "again.json"), "--public-dir", pub]) == judge.EXIT_USED


def test_c_error_frames_uniform_and_contract_opaque(fresh_root, client_factory):
    if not os.path.exists(os.path.join(fresh_root, "batches", "C", "secret.json")):
        pytest.skip("no attention batch")
    c = client_factory(fresh_root, "C")
    h, _ = c.call({"rev": wire.REV, "op": "list", "request_id": "l", "byte_count": 0})
    contracts = {json.dumps(describe(c, tid)["contract"], sort_keys=True) for tid in h["targets"]}
    assert len(contracts) == 1
    for word in ATTN_WORDS[:12]:
        assert word not in next(iter(contracts))


def test_c_response_time_flat(fresh_root, monkeypatch):
    if not os.path.exists(os.path.join(fresh_root, "batches", "C", "secret.json")):
        pytest.skip("no attention batch")
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", fresh_root)
    w = oracle_worker.Worker("C")
    rng = random.Random(5)
    q, k, v = t3(rng, 4, 16, 16), t3(rng, 2, 16, 16), t3(rng, 2, 16, 16)
    times = {"supported": [], "negative": []}
    for t in w.secret["targets"]:
        t0 = time.monotonic()
        w.handle(*attn_query(t["id"], q, k, v, "tm"))
        times[t["class"]].append(time.monotonic() - t0)
    floor = oracle_worker.FLOOR_BASE_S + oracle_worker.FLOOR_PER_ATTN_UNIT_S * 4 * 16 * 16 * 32
    allt = times["supported"] + times["negative"]
    assert min(allt) >= floor and max(allt) - min(allt) < 0.25 * floor
    assert abs(statistics.median(times["supported"]) - statistics.median(times["negative"])) < 0.05 * floor

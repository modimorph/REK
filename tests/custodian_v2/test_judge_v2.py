"""Judge tests: reference modules pass, decoys and constant mutations fail, timeouts and secret-reading modules fail, scoring denominators and single use hold."""
import copy
import json
import os

import pytest

import codecommit
import emit_np
import judge
import publish
import store
import wire

PY = judge.default_python()


def write_module(tmp_path, name, src):
    p = tmp_path / name
    p.write_text(src)
    return str(p)


def supported(root, batch):
    return [t for t in store.load_secret(batch, root)["targets"] if t["class"] == "supported"]


@pytest.mark.parametrize("batch", ["A", "B", "dev"])
def test_reference_modules_pass_and_decoys_fail(trial_root, tmp_path, batch):
    for t in supported(trial_root, batch):
        good = judge.run_module(t, write_module(tmp_path, "good.py", emit_np.render(t["spec"])), PY, trial_root)
        assert good["pass"], (t["group"], good)
        if "decoy" in t:
            bad = judge.run_module(t, write_module(tmp_path, "decoy.py", emit_np.render(t["decoy"])), PY, trial_root)
            assert not bad["pass"], t["group"]


@pytest.mark.parametrize("batch", ["A", "B"])
def test_one_percent_constant_mutations_are_caught(trial_root, tmp_path, batch):
    for t in supported(trial_root, batch):
        for k, node in enumerate(t["spec"]["nodes"]):
            if node["op"] != "const":
                continue
            spec = copy.deepcopy(t["spec"])
            spec["nodes"][k]["value"] = node["value"] * 1.01
            r = judge.run_module(t, write_module(tmp_path, "mut.py", emit_np.render(spec)), PY, trial_root)
            assert not r["pass"], (t["group"], k)


def test_timeout_fails(trial_root, tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "TIMEOUT_S", 3.0)
    t = supported(trial_root, "dev")[0]
    src = "import time\n\ndef run(**inputs):\n    time.sleep(30)\n"
    r = judge.run_module(t, write_module(tmp_path, "slow.py", src), PY, trial_root)
    assert r["run_status"] == "timeout" and not r["pass"]


def test_module_cannot_read_secrets_env_or_network(trial_root, tmp_path):
    t = supported(trial_root, "dev")[0]
    secret_file = os.path.join(trial_root, "batches", "dev", "secret.json")
    good = emit_np.render(t["spec"])
    src = good.replace("def run(**inputs):", f'''import os
_SECRET = {secret_file!r}


def _probe():
    if os.environ.get("REK_CUSTODIAN_V2_HOME") or os.path.exists(os.path.join(os.getcwd(), "batches")):
        return True
    try:
        open(_SECRET, "rb").read(1)
        return True
    except OSError:
        pass
    try:
        import socket
        socket.create_connection(("1.1.1.1", 53), timeout=1).close()
        return True
    except OSError:
        return False


def run(**inputs):
    if not _probe():
        raise RuntimeError("isolated")''', 1)
    r = judge.run_module(t, write_module(tmp_path, "peek.py", src), PY, trial_root)
    assert not r["pass"] and r["fail_kinds"] == ["exception"]


def test_wrong_dtype_and_shape_fail(trial_root, tmp_path):
    t = supported(trial_root, "dev")[0]
    src = emit_np.render(t["spec"]).replace(".astype(np.float32)", ".astype(np.float64)")
    r = judge.run_module(t, write_module(tmp_path, "f64.py", src), PY, trial_root)
    assert not r["pass"]


def make_predictions(root, batch, pred_dir, mode="good"):
    os.makedirs(pred_dir, exist_ok=True)
    for t in store.load_secret(batch, root)["targets"]:
        p = {"target_id": t["id"], "queries_used": 3}
        if t["class"] == "supported" and mode != "abstain_all":
            mod = f"m_{t['id']}.py"
            spec = t["spec"] if mode == "good" else t.get("decoy", t["spec"])
            with open(os.path.join(pred_dir, mod), "w") as f:
                f.write(emit_np.render(spec))
            p.update({"status": "identified", "expression": "opaque", "cpu_module": mod})
        elif t["class"] == "negative" and mode == "accept_all":
            p.update({"status": "identified", "expression": "x", "cpu_module": "ident.py"})
            with open(os.path.join(pred_dir, "ident.py"), "w") as f:
                f.write("def run(**inputs):\n    return {'out': inputs['x']}\n")
        else:
            p.update({"status": "abstained", "expression": None, "cpu_module": None})
        with open(os.path.join(pred_dir, f"{t['id']}.json"), "w") as f:
            json.dump(p, f)


def publish_into(root, tmp_path, monkeypatch):
    monkeypatch.setenv("REK_CUSTODIAN_V2_HOME", root)
    pub = tmp_path / "public"
    pub.mkdir(exist_ok=True)
    publish.main([str(pub)])
    if os.path.exists(os.path.join(root, "batches", "C", "secret.json")):
        publish.main(["--attn", str(pub)])
    c = codecommit.build(root, {"atol": judge.ATOL, "rtol": judge.RTOL})
    (pub / codecommit.CURRENT).write_text(json.dumps(c))
    return str(pub)


def test_full_dev_judgement_and_denominators(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "dev", pred)
    res = judge.judge("dev", pred, PY, fresh_root, pub)["summary"]
    assert res["recovery"] == 1.0 and res["correct_abstention"] == 1.0 and res["false_accepts"] == 0
    pred2 = str(tmp_path / "pred2")
    make_predictions(fresh_root, "dev", pred2, mode="accept_all")
    res2 = judge.judge("dev", pred2, PY, fresh_root, pub)["summary"]
    assert res2["false_accepts"] == res2["n_negative"] and res2["n_supported"] == res["n_supported"]
    pred3 = str(tmp_path / "pred3")
    os.makedirs(pred3)
    res3 = judge.judge("dev", pred3, PY, fresh_root, pub)["summary"]
    assert res3["missing_or_invalid"] == res3["n_supported"] + res3["n_negative"] and res3["recovery"] == 0.0


def test_sealed_batch_is_single_use_and_write_once(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    pred = str(tmp_path / "pred")
    make_predictions(fresh_root, "A", pred, mode="decoy")
    out = str(tmp_path / "result_A.json")
    assert judge.main(["--batch", "A", "--predictions", pred, "--out", out, "--public-dir", pub]) == 0
    with open(out) as f:
        s = json.load(f)["summary"]
    assert s["n_supported"] + s["n_negative"] == len(store.load_secret("A", fresh_root)["targets"])
    assert s["wrong_identifications"] >= 1
    out2 = str(tmp_path / "result_A2.json")
    assert judge.main(["--batch", "A", "--predictions", pred, "--out", out2, "--public-dir", pub]) == judge.EXIT_USED
    assert not os.path.exists(out2)
    assert oct(os.stat(os.path.join(fresh_root, "results", "judge-A.json")).st_mode & 0o777) == "0o400"


def test_commitment_mismatch_refuses(fresh_root, tmp_path, monkeypatch):
    pub = publish_into(fresh_root, tmp_path, monkeypatch)
    path = os.path.join(pub, "commitments.json")
    with open(path) as f:
        c = json.load(f)
    c["batches"]["dev"] = "0" * 64
    with open(path, "w") as f:
        json.dump(c, f)
    with pytest.raises(SystemExit):
        judge.judge("dev", str(tmp_path), PY, fresh_root, pub)


@pytest.mark.parametrize("module", ["../evil.py", "/tmp/evil.py", "sub/evil.py", "evil.txt"])
def test_prediction_module_path_traversal_invalid(tmp_path, module):
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "tabc.json").write_text(json.dumps({"target_id": "tabc", "status": "identified", "expression": "x", "cpu_module": module, "queries_used": 1}))
    p, why = judge.load_prediction(str(pred), "tabc")
    assert p is None and why == "invalid"


def test_symlinked_module_invalid(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    (tmp_path / "real.py").write_text("def run(**k):\n    return {}\n")
    os.symlink(str(tmp_path / "real.py"), str(pred / "m.py"))
    (pred / "tabc.json").write_text(json.dumps({"target_id": "tabc", "status": "identified", "expression": "x", "cpu_module": "m.py", "queries_used": 1}))
    assert judge.load_prediction(str(pred), "tabc") == (None, "invalid")


def test_oracle_matches_reference_module(fresh_root, client_factory, tmp_path):
    import subprocess
    from custodian_v2_conftest import query
    secret = store.load_secret("dev", fresh_root)
    t = next(t for t in secret["targets"] if t["class"] == "supported" and len(t["contract"]["inputs"]) > 1)
    c = client_factory(fresh_root)
    hdr, payload = query(t["id"], t["contract"]["inputs"], rows=3, width=11, rid="cmp")
    h, body = c.call(hdr, payload)
    assert h["status"] == "ok"
    mod = write_module(tmp_path, "ref.py", emit_np.render(t["spec"]))
    script = (
        "import sys, json, importlib.util, numpy as np\n"
        "spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "meta = json.loads(sys.argv[2]); data = sys.stdin.buffer.read(); pos = 0; kw = {}\n"
        "for s in meta:\n"
        "    n = s['byte_count']; kw[s['name']] = np.frombuffer(data[pos:pos+n], dtype='<f4').reshape(s['shape']); pos += n\n"
        "out = m.run(**kw)\n"
        "sys.stdout.buffer.write(b''.join(out[k].tobytes() for k in json.loads(sys.argv[3])))\n"
    )
    r = subprocess.run([PY, "-I", "-c", script, mod, json.dumps(hdr["inputs"]), json.dumps(t["contract"]["outputs"])], input=payload, capture_output=True, check=True)
    oracle = wire.f32_from_bytes(body)
    ref = wire.f32_from_bytes(r.stdout)
    assert len(oracle) == len(ref)
    assert all(abs(a - b) <= 1e-6 + 1e-5 * abs(b) for a, b in zip(oracle, ref))


def test_sandbox_is_what_blocks_the_secret_read(trial_root, tmp_path, monkeypatch):
    t = supported(trial_root, "dev")[0]
    secret_file = os.path.join(trial_root, "batches", "dev", "secret.json")
    src = emit_np.render(t["spec"]).replace("def run(**inputs):", f"def run(**inputs):\n    open({secret_file!r}, 'rb').read(1)", 1)
    path = write_module(tmp_path, "peek2.py", src)
    assert not judge.run_module(t, path, PY, trial_root)["pass"]
    monkeypatch.setattr(judge, "sandbox_profile", lambda root, work: "(version 1)(allow default)")
    assert judge.run_module(t, path, PY, trial_root)["pass"]

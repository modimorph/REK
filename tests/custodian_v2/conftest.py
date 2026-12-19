"""Fixtures for custodian_v2 tests: a throwaway secret root generated from the real secret generator, and a framed-stdio worker client."""
import hashlib
import os
import shutil
import struct
import subprocess
import sys

import pytest

sys.modules.setdefault("custodian_v2_conftest", sys.modules[__name__])

REPO = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
CV2 = os.path.join(REPO, "custodian_v2")
HELPERS = os.path.dirname(os.path.abspath(__file__))
for p in (CV2, HELPERS):
    if p not in sys.path:
        sys.path.insert(0, p)

import store  # noqa: E402
import wire  # noqa: E402

REAL_ROOT = os.path.realpath(os.environ["REK_CUSTODIAN_V2_HOME"]) if os.environ.get("REK_CUSTODIAN_V2_HOME") else os.path.join(os.sep, "nonexistent", "rek-custodian-v2-root")
WORKER_PY = shutil.which("python3") or sys.executable


@pytest.fixture(scope="session")
def trial_root(tmp_path_factory):
    gen = os.path.join(REAL_ROOT, "gen")
    if not os.path.isdir(gen):
        pytest.skip("secret generator not present on this machine")
    root = os.path.realpath(str(tmp_path_factory.mktemp("rekv2root")))
    shutil.copytree(gen, os.path.join(root, "gen"))
    subprocess.run([WORKER_PY, "-I", os.path.join(root, "gen", "generate.py"), REPO], check=True, capture_output=True)
    gen_attn = os.path.join(REAL_ROOT, "gen_attn")
    if os.path.isdir(gen_attn):
        shutil.copytree(gen_attn, os.path.join(root, "gen_attn"))
        subprocess.run([WORKER_PY, "-I", os.path.join(root, "gen_attn", "generate_attn.py"), REPO, root], check=True, capture_output=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def fresh_root(trial_root, tmp_path):
    root = os.path.realpath(str(tmp_path / "root"))
    os.makedirs(root)
    shutil.copytree(os.path.join(trial_root, "gen"), os.path.join(root, "gen"))
    if os.path.isdir(os.path.join(trial_root, "gen_attn")):
        shutil.copytree(os.path.join(trial_root, "gen_attn"), os.path.join(root, "gen_attn"))
    shutil.copytree(os.path.join(trial_root, "batches"), os.path.join(root, "batches"))
    yield root
    shutil.rmtree(os.path.join(root, "gen"), ignore_errors=True)
    shutil.rmtree(os.path.join(root, "gen_attn"), ignore_errors=True)
    shutil.rmtree(os.path.join(root, "batches"), ignore_errors=True)


class Client:
    def __init__(self, root, batch="dev"):
        env = {"PATH": "/usr/bin:/bin", "REK_CUSTODIAN_V2_HOME": root}
        self.p = subprocess.Popen([WORKER_PY, "-I", os.path.join(CV2, "oracle_worker.py"), "--batch", batch],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd="/")

    def send_raw(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def send(self, header, payload=b""):
        hb = wire.canonical_json(header)
        self.send_raw(struct.pack(">I", len(hb)) + hb + payload)

    def recv_raw(self):
        (n,) = struct.unpack(">I", wire.read_exact(self.p.stdout, 4))
        hb = wire.read_exact(self.p.stdout, n)
        h = wire.loads_strict(hb)
        body = wire.read_exact(self.p.stdout, h["byte_count"]) if h["byte_count"] else b""
        return hb, h, body

    def recv(self):
        _, h, body = self.recv_raw()
        return h, body

    def call(self, header, payload=b""):
        self.send(header, payload)
        return self.recv()

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        self.p.wait(timeout=10)


@pytest.fixture()
def client_factory():
    made = []

    def make(root, batch="dev"):
        c = Client(root, batch)
        made.append(c)
        return c
    yield make
    for c in made:
        if c.p.poll() is None:
            c.p.kill()
            c.p.wait()


def tensor(name, rows, width, values=None, seed=0):
    import random
    rng = random.Random(seed)
    shape = [rows, width] if name in ("x", "r") else [width]
    n = rows * width if name in ("x", "r") else width
    vals = values if values is not None else [rng.uniform(-2.0, 2.0) for _ in range(n)]
    data = wire.f32_to_bytes(vals)
    return {"name": name, "dtype": "float32", "shape": shape, "byte_count": len(data), "sha256": hashlib.sha256(data).hexdigest()}, data


def query(tid, names, rows=2, width=8, rid="q1", seed=0):
    specs, chunks = [], []
    for n in names:
        s, d = tensor(n, rows, width, seed=seed)
        specs.append(s)
        chunks.append(d)
    payload = b"".join(chunks)
    return {"rev": wire.REV, "op": "query", "request_id": rid, "target_id": tid, "inputs": specs, "byte_count": len(payload)}, payload


def describe(c, tid, rid="d1"):
    h, _ = c.call({"rev": wire.REV, "op": "describe", "request_id": rid, "target_id": tid, "byte_count": 0})
    return h

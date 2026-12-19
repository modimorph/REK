"""Secret-root resolution, durable atomic JSON writes, write-once receipts and loading of a batch's sealed secrets and extension ops."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import re
from contextlib import contextmanager

from wire import canonical_json, framed_digest, loads_strict, sha256_hex

BATCH_RE = re.compile(r"^(A|B|dev|C|attn_dev)$")
ATTN_BATCHES = ("C", "attn_dev")
DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".rek-custodian-v2")


def secrets_root() -> str:
    return os.path.realpath(os.environ.get("REK_CUSTODIAN_V2_HOME") or DEFAULT_ROOT)


def check_batch(batch: str) -> str:
    if not isinstance(batch, str) or not BATCH_RE.match(batch):
        raise ValueError("bad batch")
    return batch


def batch_dir(batch: str, root: str | None = None) -> str:
    return os.path.join(root or secrets_root(), "batches", check_batch(batch))


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: str, data: bytes) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, mode=0o700, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_dir(d)


def atomic_write_json(path: str, obj) -> None:
    atomic_write_bytes(path, canonical_json(obj))


def write_once(path: str, data: bytes) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o400)
    _fsync_dir(d)


def read_json(path: str):
    with open(path, "rb") as f:
        return loads_strict(f.read())


@contextmanager
def locked(path: str):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def load_secret(batch: str, root: str | None = None) -> dict:
    return read_json(os.path.join(batch_dir(batch, root), "secret.json"))


def gen_dir_name(batch: str | None) -> str:
    return "gen_attn" if batch in ATTN_BATCHES else "gen"


def ext_path(root: str | None = None, batch: str | None = None) -> str:
    name = "ext_attn.py" if batch in ATTN_BATCHES else "ext_ops.py"
    return os.path.join(root or secrets_root(), gen_dir_name(batch), name)


def load_ext(root: str | None = None, batch: str | None = None):
    path = ext_path(root, batch)
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("rek_v2_ext_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen_sources(root: str | None = None, batch: str | None = None) -> list:
    gdir = os.path.join(root or secrets_root(), gen_dir_name(batch))
    out = []
    for name in sorted(os.listdir(gdir)):
        if name.endswith(".py"):
            with open(os.path.join(gdir, name), "rb") as f:
                out.append([name, sha256_hex(f.read())])
    return out


def commitment(batch: str, root: str | None = None) -> str:
    with open(os.path.join(batch_dir(batch, root), "secret.json"), "rb") as f:
        secret_bytes = f.read()
    sources = gen_sources(root, batch)
    return framed_digest("rek.v2.commit", [batch.encode(), secret_bytes, canonical_json(sources)])


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True)

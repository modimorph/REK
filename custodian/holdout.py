"""Fixed first-run holdout: 12 widths x 2 row counts x 8 data classes per target, with cached independent expected outputs."""
import hashlib
import math
import os
from pathlib import Path

import numpy as np

from custodian.manifest import entry, load_manifest, manifest_bytes
from custodian.reference import apply_entry
from custodian.streams import stream

WIDTHS = (1, 2, 7, 31, 32, 33, 127, 128, 129, 511, 1024, 4096)
ROWS = (1, 9)
CLASSES = tuple(range(1, 9))


def _loguniform(rng, lo, hi, size):
    return np.exp(rng.uniform(math.log(lo), math.log(hi), size))


def _signs(rng, size):
    return rng.choice(np.array([-1.0, 1.0]), size=size)


def _generate(c, rng, r, w):
    if c == 1:
        a = rng.standard_normal((r, w))
    elif c == 2:
        a = rng.uniform(-8.0, 8.0, (r, w))
    elif c == 3:
        a = rng.standard_normal((r, w)) * _loguniform(rng, 1e-8, 1e-2, (r, 1))
    elif c == 4:
        a = np.zeros((r, w))
        for i in range(r):
            if i % 3 == 1:
                a[i, :] = -0.0
            elif i % 3 == 2:
                a[i, rng.random(w) < 0.5] = -0.0
        if r == 1 and w >= 2:
            a[0, 1::2] = -0.0
    elif c == 5:
        a = np.broadcast_to(_signs(rng, (r, 1)) * _loguniform(rng, 1e-3, 8.0, (r, 1)), (r, w)).copy()
    elif c == 6:
        a = _signs(rng, (r, 1)) + _signs(rng, (r, w)) * _loguniform(rng, 1e-4, 1e-2, (r, w))
    elif c == 7:
        a = np.zeros((r, w))
        pos = rng.integers(0, w, size=r)
        sg = _signs(rng, r)
        for i in range(r):
            a[i, pos[i]] = 32.0 * sg[i]
    else:
        alt = np.where(np.arange(w) % 2 == 0, 1.0, -1.0)
        a = rng.uniform(0.0, 256.0, (r, w)) * alt
        k = min(w, 4)
        a[:, :k] = 256.0 * alt[:k]
    return np.ascontiguousarray(a.astype(np.float32))


def case_id(w, r, c):
    return f"w{w:04d}_r{r:02d}_c{c}"


def cases(private_dir, tid):
    entropy = bytes.fromhex(load_manifest(private_dir)["entropy"])
    entry(private_dir, tid)
    out = []
    for w in WIDTHS:
        for r in ROWS:
            for c in CLASSES:
                rng = stream(entropy, f"holdout/{tid}/{w}/{r}/{c}")
                out.append((case_id(w, r, c), _generate(c, rng, r, w)))
    return out


def _cache_path(private_dir, tid):
    return Path(private_dir) / "holdout_cache" / f"{tid}.npz"


def _manifest_tag(private_dir):
    return hashlib.sha256(manifest_bytes(private_dir)).hexdigest()


def build_expected(private_dir, tid):
    ent = entry(private_dir, tid)
    arrays = {cid: apply_entry(ent, x) for cid, x in cases(private_dir, tid)}
    path = _cache_path(private_dir, tid)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f"{tid}.tmp.{os.getpid()}.npz")
    np.savez(tmp, __manifest=np.array(_manifest_tag(private_dir)), **arrays)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return arrays


def expected(private_dir, tid, case_id):
    path = _cache_path(private_dir, tid)
    if path.exists():
        with np.load(path) as z:
            if str(z["__manifest"]) == _manifest_tag(private_dir):
                return z[case_id]
    return build_expected(private_dir, tid)[case_id]

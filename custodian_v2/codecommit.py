"""Code commitment for REK v2: sha256 of every custodian source file, the judge tolerances and the committed secret-root path digest, written once and checked by the judge and verify."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import store  # noqa: E402
from wire import canonical_json, loads_strict, sha256_hex  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CURRENT = "code_commitment_5.json"
FILES = ("attention.py", "codecommit.py", "holdout.py", "judge.py", "judge_child.py", "oracle_worker.py", "publish.py",
         "semantics.py", "store.py", "verify.py", "wire.py")


def root_digest(root: str) -> str:
    return sha256_hex(os.path.realpath(root).encode())


def file_digests() -> dict:
    out = {}
    for name in FILES:
        with open(os.path.join(HERE, name), "rb") as f:
            out[name] = sha256_hex(f.read())
    return out


def build(root: str, tolerances: dict) -> dict:
    body = {"schema": "rek.v2.code_commitment/1", "files": file_digests(), "tolerance": tolerances,
            "root_path_sha256": root_digest(root)}
    body["digest"] = sha256_hex(canonical_json(body))
    return body


def check(public_dir: str, tolerances: dict) -> dict:
    with open(os.path.join(public_dir, CURRENT), "rb") as f:
        c = loads_strict(f.read())
    body = {k: v for k, v in c.items() if k != "digest"}
    if sha256_hex(canonical_json(body)) != c["digest"]:
        raise SystemExit("code commitment digest broken")
    if c["files"] != file_digests():
        raise SystemExit("custodian code differs from the code commitment")
    if c["tolerance"] != tolerances:
        raise SystemExit("tolerances differ from the code commitment")
    return c


def main(argv=None):
    import judge
    argv = sys.argv[1:] if argv is None else argv
    public_dir = argv[0] if argv else os.path.join(HERE, "public")
    path = os.path.join(public_dir, CURRENT)
    if os.path.exists(path):
        print("code commitment exists; write a new amendment instead", file=sys.stderr)
        return 7
    c = build(store.secrets_root(), {"atol": judge.ATOL, "rtol": judge.RTOL})
    with open(path, "w") as f:
        f.write(store.dumps(c) + "\n")
    print("code", c["digest"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

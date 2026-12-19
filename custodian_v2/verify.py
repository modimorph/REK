"""Recomputes each batch commitment from the custodian secret root and compares it with the public commitment file and the write-once receipt."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import codecommit  # noqa: E402
import judge  # noqa: E402
import store  # noqa: E402
from wire import sha256_hex  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "public", "commitments.json")) as f:
        public = json.load(f)
    receipt = store.read_json(os.path.join(store.secrets_root(), "receipts", "commitments.json"))
    ok = receipt == public
    for batch, digest in sorted(public["batches"].items()):
        actual = store.commitment(batch)
        ok &= actual == digest
        print(batch, digest, "ok" if actual == digest else "MISMATCH")
    with open(os.path.join(HERE, "..", "protocols", "v2", "PREREG.md"), "rb") as f:
        pre = sha256_hex(f.read())
    ok &= pre == public.get("prereg_sha256")
    print("prereg", pre, "ok" if pre == public.get("prereg_sha256") else "MISMATCH")
    print("receipt", "ok" if receipt == public else "MISMATCH")
    try:
        code = codecommit.check(os.path.join(HERE, "public"), {"atol": judge.ATOL, "rtol": judge.RTOL})
        root_ok = code["root_path_sha256"] == codecommit.root_digest(store.secrets_root())
        print("code", code["digest"], "ok" if root_ok else "ROOT MISMATCH")
        ok &= root_ok
    except SystemExit as e:
        print("code MISMATCH", e)
        ok = False
    attn_path = os.path.join(HERE, "public", "commitments_attn.json")
    if os.path.exists(attn_path):
        with open(attn_path) as f:
            attn = json.load(f)
        areceipt = store.read_json(os.path.join(store.secrets_root(), "receipts", "commitments_attn.json"))
        ok &= areceipt == attn
        for batch, digest in sorted(attn["batches"].items()):
            actual = store.commitment(batch)
            ok &= actual == digest
            print(batch, digest, "ok" if actual == digest else "MISMATCH")
        with open(os.path.join(HERE, "..", "protocols", "v2", "AMENDMENT-2.md"), "rb") as f:
            a2 = sha256_hex(f.read())
        ok &= a2 == attn["amendment2_sha256"]
        print("amendment2", a2, "ok" if a2 == attn["amendment2_sha256"] else "MISMATCH")
        print("receipt_attn", "ok" if areceipt == attn else "MISMATCH")
    for old in ("code_commitment.json", "code_commitment_2.json", "code_commitment_3.json", "code_commitment_4.json"):
        if os.path.exists(os.path.join(HERE, "public", old)) and old != codecommit.CURRENT:
            print(old, "superseded by", codecommit.CURRENT)
    for b in ("A", "B", "C"):
        rdir = os.path.join(store.secrets_root(), "receipts")
        state = [n for n in ("claim", "result") if os.path.exists(os.path.join(rdir, f"judge-{b}.{n}.json"))]
        print(f"judge-{b}", "+".join(state) if state else "unused")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())

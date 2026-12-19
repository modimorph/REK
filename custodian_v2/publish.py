"""Writes the public side of REK v2 batches: opaque target lists, commitment digests and the dev reveal, plus write-once commitment receipts in the secret root."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import store  # noqa: E402
from wire import canonical_json, sha256_hex  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = "python3 -I custodian_v2/oracle_worker.py --batch {b}"


def public_batch(batch, secret, digest):
    return {
        "schema": "rek.v2.public_batch/1",
        "batch": batch,
        "rev": "rek.proto/2",
        "prediction_schema": "rek.pred/2",
        "targets": sorted(t["id"] for t in secret["targets"]),
        "count": len(secret["targets"]),
        "worker": WORKER.format(b=batch),
        "commitment": digest,
    }


def dev_reveal(secret):
    out = []
    for t in secret["targets"]:
        item = {"target_id": t["id"], "class": t["class"], "contract": t["contract"]}
        if t.get("kind") == "dag":
            item["spec"] = t["spec"]
        else:
            item["behaviour"] = t["fn"]
            item["params"] = t.get("params", {})
        out.append(item)
    return {"schema": "rek.v2.dev_reveal/1", "batch": "dev", "targets": sorted(out, key=lambda r: r["target_id"])}


def attn_reveal(secret):
    out = []
    for t in secret["targets"]:
        item = {"target_id": t["id"], "class": t["class"], "contract": t["contract"], "params": t["params"]}
        if t["kind"] != "attn":
            item["behaviour"] = t["fn"]
        out.append(item)
    return {"schema": "rek.v2.attn_dev_reveal/1", "batch": "attn_dev", "targets": sorted(out, key=lambda r: r["target_id"])}


def main_attn(public_dir):
    root = store.secrets_root()
    digests = {}
    for batch in store.ATTN_BATCHES:
        secret = store.load_secret(batch, root)
        digests[batch] = store.commitment(batch, root)
        with open(os.path.join(public_dir, f"batch_{batch}.json"), "w") as f:
            f.write(store.dumps(public_batch(batch, secret, digests[batch])) + "\n")
        if batch == "attn_dev":
            with open(os.path.join(public_dir, "attn_dev_reveal.json"), "w") as f:
                f.write(store.dumps(attn_reveal(secret)) + "\n")
    commitments = {"schema": "rek.v2.commitments_attn/1", "batches": digests}
    amend = os.path.join(HERE, "..", "protocols", "v2", "AMENDMENT-2.md")
    with open(amend, "rb") as f:
        commitments["amendment2_sha256"] = sha256_hex(f.read())
    with open(os.path.join(public_dir, "commitments_attn.json"), "w") as f:
        f.write(store.dumps(commitments) + "\n")
    receipt = os.path.join(root, "receipts", "commitments_attn.json")
    if not os.path.exists(receipt):
        store.write_once(receipt, canonical_json(commitments))
    for b, d in digests.items():
        print(b, d)
    print("amendment2", commitments["amendment2_sha256"])
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--attn":
        return main_attn(argv[1] if len(argv) > 1 else os.path.join(HERE, "public"))
    public_dir = argv[0] if argv else os.path.join(HERE, "public")
    root = store.secrets_root()
    digests = {}
    for batch in ("A", "B", "dev"):
        secret = store.load_secret(batch, root)
        digests[batch] = store.commitment(batch, root)
        with open(os.path.join(public_dir, f"batch_{batch}.json"), "w") as f:
            f.write(store.dumps(public_batch(batch, secret, digests[batch])) + "\n")
        if batch == "dev":
            with open(os.path.join(public_dir, "dev_reveal.json"), "w") as f:
                f.write(store.dumps(dev_reveal(secret)) + "\n")
    prereg = os.path.join(HERE, "..", "protocols", "v2", "PREREG.md")
    commitments = {"schema": "rek.v2.commitments/1", "batches": digests}
    if os.path.exists(prereg):
        with open(prereg, "rb") as f:
            commitments["prereg_sha256"] = sha256_hex(f.read())
    with open(os.path.join(public_dir, "commitments.json"), "w") as f:
        f.write(store.dumps(commitments) + "\n")
    receipt = os.path.join(root, "receipts", "commitments.json")
    if not os.path.exists(receipt):
        store.write_once(receipt, canonical_json(commitments))
    for b, d in digests.items():
        print(b, d)
    if "prereg_sha256" in commitments:
        print("prereg", commitments["prereg_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

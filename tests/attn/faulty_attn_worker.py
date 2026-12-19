"""Test-only rek.proto/2 worker with two targets: "good" is plain softmax attention, "bad" misbehaves in the mode given on the command line from its Nth query on."""

import hashlib
import json
import struct
import sys
import time

import numpy as np

MODE, AT = sys.argv[1], int(sys.argv[2])
CONTRACT = {"inputs": ["q", "k", "v"], "outputs": ["out"], "dtype": "float32", "heads": [1, 16], "length": [1, 128],
            "dim": [1, 128], "max_work": 1048576, "abs_bound": 4096.0,
            "budget": {"queries": 24, "elements": 131072, "seconds": 60.0}}


def read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            sys.exit(0)
        buf += chunk
    return buf


def raw_send(header_bytes, payload=b""):
    sys.stdout.buffer.write(struct.pack(">I", len(header_bytes)) + header_bytes + payload)
    sys.stdout.buffer.flush()


def send(header, payload=b""):
    raw_send(json.dumps(dict(header, rev="rek.proto/2", byte_count=len(payload)), sort_keys=True).encode(), payload)


def attention(q, k, v, tile_large_groups=False):
    group = q.shape[0] // k.shape[0]
    if tile_large_groups and group >= 6:
        kk, vv = np.tile(k, (group, 1, 1)), np.tile(v, (group, 1, 1))
    else:
        kk, vv = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)
    s = np.einsum("hid,hjd->hij", q, kk) / np.sqrt(q.shape[2])
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hij,hjd->hid", p, vv).astype("<f4")


def main():
    count = {"good": 0, "bad": 0}
    while True:
        header = json.loads(read_exact(struct.unpack(">I", read_exact(4))[0]))
        payload = read_exact(int(header.get("byte_count", 0)))
        rid, op = header.get("request_id"), header.get("op")
        if op == "list":
            send({"status": "ok", "request_id": rid, "targets": ["bad", "good"]})
            continue
        if op == "close":
            send({"status": "ok", "request_id": rid})
            return
        if op == "describe":
            send({"status": "ok", "request_id": rid, "contract": CONTRACT})
            continue
        tid = header["target_id"]
        count[tid] += 1
        arrays, pos = {}, 0
        for item in header["inputs"]:
            blob = payload[pos:pos + item["byte_count"]]
            pos += item["byte_count"]
            arrays[item["name"]] = np.frombuffer(blob, dtype="<f4").reshape(item["shape"]).astype(np.float64)
        switch = tid == "bad" and MODE == "group_switch" and count[tid] >= AT
        out = attention(arrays["q"], arrays["k"], arrays["v"], tile_large_groups=switch)
        body = out.tobytes()
        meta = {"name": "out", "dtype": "float32", "shape": list(out.shape), "byte_count": len(body),
                "sha256": hashlib.sha256(body).hexdigest()}
        reply = {"status": "ok", "request_id": rid, "outputs": [meta], "seen": count[tid]}
        if tid == "bad" and count[tid] >= AT:
            if MODE == "hang":
                time.sleep(3600)
            if MODE == "huge_len":
                sys.stdout.buffer.write(struct.pack(">I", 2 ** 31))
                sys.stdout.buffer.flush()
                time.sleep(3600)
            if MODE == "bad_json":
                raw_send(b"{not json")
                continue
            if MODE == "wrong_request_id":
                reply["request_id"] = "other"
            if MODE == "corrupt_body":
                body = bytes([body[0] ^ 1]) + body[1:]
            if MODE == "missing_outputs":
                del reply["outputs"]
            if MODE == "shape_mismatch":
                meta["shape"] = [1, 2, 3]
        send(reply, body)


if __name__ == "__main__":
    main()

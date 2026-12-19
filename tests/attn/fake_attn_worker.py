"""Local fake rek.proto/2 attention worker: hidden targets from a JSON argument, AMENDMENT-2 limits and budgets, independent float64 reference."""

import hashlib
import json
import math
import struct
import sys

import numpy as np

QUERIES = 24
ELEMENTS = 131072


def allowed(params, ip, j):
    mask, w = params["mask"], params.get("window")
    if mask == "none":
        return True
    if mask == "causal":
        return j <= ip
    if mask == "window":
        return abs(j - ip) < w
    return ip - w < j <= ip


def reference(params, q, k, v):
    hq, lq, d = q.shape
    hkv, lk, _ = k.shape
    group = hq // hkv
    out = np.zeros((hq, lq, v.shape[2]))
    offset = lk - lq if params["align"] == "bottom_right" else 0
    scale = 1.0 / math.sqrt(d) if params["scale"] == "rsqrt_d" else params["scale"]
    for h in range(hq):
        kv = h // group if params["grouping"] == "blocked" else h % hkv
        for i in range(lq):
            ip = i + offset
            js = [j for j in range(lk) if allowed(params, ip, j)]
            if not js:
                out[h, i, :] = np.nan if params["masked"] == "nan" else 0.0
                continue
            s = np.array([scale * float(np.dot(q[h, i], k[kv, j])) for j in js])
            if params.get("softcap"):
                c = params["softcap"]
                s = c * np.tanh(s / c)
            if params.get("length_scale"):
                s = s * (1.0 + 0.01 * lk)
            p = np.exp(s - s.max())
            p /= p.sum()
            out[h, i, :] = sum(p[n] * v[kv, j] for n, j in enumerate(js))
    return out


def contract():
    return {"inputs": ["q", "k", "v"], "outputs": ["out"], "dtype": "float32", "heads": [1, 16], "length": [1, 128],
            "dim": [1, 128], "max_work": 1048576, "abs_bound": 4096.0,
            "budget": {"queries": QUERIES, "elements": ELEMENTS, "seconds": 60.0}}


def read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            sys.exit(0)
        buf += chunk
    return buf


def send(header, payload=b""):
    header = dict(header, rev="rek.proto/2", byte_count=len(payload))
    raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(raw)) + raw + payload)
    sys.stdout.buffer.flush()


def error(rid, code):
    send({"status": "error", "request_id": rid, "error": code})


def valid_shapes(q, k, v):
    if len(q) != 3 or len(k) != 3 or len(v) != 3:
        return False
    hq, lq, d = q
    hkv, lk, d2 = k
    hkv2, lk2, dv = v
    if d != d2 or hkv != hkv2 or lk != lk2:
        return False
    if not (1 <= hkv <= hq <= 16 and hq % hkv == 0 and 1 <= lq <= 128 and 1 <= lk <= 128 and 1 <= d <= 128 and 1 <= dv <= 128):
        return False
    return hq * lq * lk * (d + dv) <= 1048576


def main():
    targets = json.loads(sys.argv[1])
    state = {t: {"q": 0, "e": 0} for t in targets}
    while True:
        size = struct.unpack(">I", read_exact(4))[0]
        header = json.loads(read_exact(size))
        payload = read_exact(header["byte_count"])
        rid, op = header["request_id"], header["op"]
        if op == "close":
            send({"status": "ok", "request_id": rid})
            return
        if op == "list":
            send({"status": "ok", "request_id": rid, "targets": sorted(targets)})
            continue
        tid = header.get("target_id")
        if tid not in targets:
            error(rid, "rejected")
            continue
        if op == "describe":
            send({"status": "ok", "request_id": rid, "contract": contract()})
            continue
        st = state[tid]
        if st["q"] >= QUERIES:
            error(rid, "budget_exhausted")
            continue
        st["q"] += 1
        shapes = {i["name"]: i["shape"] for i in header["inputs"]}
        if set(shapes) != {"q", "k", "v"} or not valid_shapes(shapes["q"], shapes["k"], shapes["v"]):
            error(rid, "rejected")
            continue
        total = sum(int(np.prod(s)) for s in shapes.values())
        if st["e"] + total > ELEMENTS:
            error(rid, "budget_exhausted")
            continue
        st["e"] += total
        arrays, pos = {}, 0
        for item in header["inputs"]:
            blob = payload[pos:pos + item["byte_count"]]
            pos += item["byte_count"]
            if hashlib.sha256(blob).hexdigest() != item["sha256"]:
                error(rid, "integrity")
                break
            arrays[item["name"]] = np.frombuffer(blob, dtype="<f4").reshape(item["shape"]).astype(np.float64)
        else:
            out = reference(targets[tid], arrays["q"], arrays["k"], arrays["v"]).astype("<f4")
            blob = out.tobytes()
            send({"status": "ok", "request_id": rid, "outputs": [{"name": "out", "dtype": "float32", "shape": list(out.shape),
                  "byte_count": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}]}, blob)


if __name__ == "__main__":
    main()

"""Public attention semantics for REK v2 batch C: float64 scalar reference, header limits and deterministic adversarial holdouts (AMENDMENT-2)."""
from __future__ import annotations

import math
import random

from wire import ABS_BOUND, to_f32

MAX_HEADS = 16
MAX_LEN = 128
MAX_DIM = 128
MAX_WORK = 1 << 20
NAMES = ("q", "k", "v")
SHAPES = (
    (1, 1, 1, 1, 4, 4), (2, 2, 7, 7, 8, 8), (4, 2, 5, 13, 8, 6), (4, 2, 13, 5, 8, 6),
    (6, 3, 16, 3, 16, 8), (8, 2, 2, 17, 4, 4), (3, 1, 9, 9, 5, 7), (5, 5, 11, 4, 3, 3),
    (9, 3, 12, 12, 8, 8), (8, 8, 31, 31, 4, 4), (4, 1, 20, 6, 33, 5), (6, 2, 6, 20, 7, 9),
)
CLASSES = ("normal", "large", "near_tie", "sparse")


def kv_head(h, hq, hkv, grouping):
    if grouping == "interleaved":
        return h % hkv
    return h // (hq // hkv)


def allowed(i, j, lq, lk, p):
    ip = i + (lk - lq if p["align"] == "bottom_right" else 0)
    mask = p["mask"]
    if mask == "none":
        return True
    if mask == "causal":
        return j <= ip
    if mask == "window":
        return abs(j - ip) < p["window"]
    return ip - p["window"] < j <= ip


def scale_of(p, d):
    return 1.0 / math.sqrt(d) if p["scale"] == "rsqrt_d" else float(p["scale"])


def score(qrow, krow, sc, cap):
    s = sc * math.fsum(a * b for a, b in zip(qrow, krow))
    if cap is not None:
        s = cap * math.tanh(s / cap)
    return s


def attend(q, k, v, p):
    hq, lq, d = len(q), len(q[0]), len(q[0][0])
    hkv, lk, dv = len(k), len(k[0]), len(v[0][0])
    sc = scale_of(p, d)
    cap = p.get("softcap")
    out = []
    for h in range(hq):
        g = kv_head(h, hq, hkv, p["grouping"])
        rows = []
        for i in range(lq):
            js = [j for j in range(lk) if allowed(i, j, lq, lk, p)]
            if not js:
                rows.append([math.nan if p["masked"] == "nan" else 0.0] * dv)
                continue
            s = [score(q[h][i], k[g][j], sc, cap) for j in js]
            m = max(s)
            e = [math.exp(t - m) for t in s]
            z = math.fsum(e)
            rows.append([math.fsum(e[n] * v[g][j][c] for n, j in enumerate(js)) / z for c in range(dv)])
        out.append(rows)
    return out


def check_shapes(shapes):
    q, k, v = shapes["q"], shapes["k"], shapes["v"]
    if len(q) != 3 or len(k) != 3 or len(v) != 3:
        return None
    hq, lq, d = q
    hkv, lk, dk = k
    hv, lv, dv = v
    if dk != d or hv != hkv or lv != lk:
        return None
    if not (1 <= hkv <= hq <= MAX_HEADS and hq % hkv == 0):
        return None
    if not (1 <= lq <= MAX_LEN and 1 <= lk <= MAX_LEN and 1 <= d <= MAX_DIM and 1 <= dv <= MAX_DIM):
        return None
    work = hq * lq * lk * (d + dv)
    if work > MAX_WORK:
        return None
    return {"out_shape": [hq, lq, dv], "work": work, "n_el": hq * lq * d + hkv * lk * (d + dv)}


def _tensor(rng, h, l, d, scale, klass, tie_base=None):
    t = []
    for a in range(h):
        rows = []
        for b in range(l):
            if tie_base is not None:
                row = [tie_base[a][c] + 1e-4 * rng.gauss(0.0, 1.0) for c in range(d)]
            else:
                row = [scale * rng.gauss(0.0, 1.0) for _ in range(d)]
                if klass == "sparse":
                    row = [x if rng.random() < 0.3 else 0.0 for x in row]
            rows.append([to_f32(max(-ABS_BOUND, min(ABS_BOUND, x))) for x in row])
        t.append(rows)
    return t


def _ok(out):
    for h in out:
        for row in h:
            for x in row:
                f = to_f32(x)
                if f in (math.inf, -math.inf):
                    return False
    return True


def cases(target):
    p = target["params"]
    rng = random.Random(target["holdout_seed"])
    out = []
    for klass in CLASSES:
        for (hq, hkv, lq, lk, d, dv) in SHAPES:
            order = list(NAMES)
            rng.shuffle(order)
            sub = random.Random(rng.getrandbits(64))
            for attempt in range(8):
                shrink = 0.5 ** attempt
                big = 6.0 * shrink if klass == "large" else 1.0
                q = _tensor(sub, hq, lq, d, big, klass)
                if klass == "near_tie":
                    base = [[sub.gauss(0.0, 1.0) for _ in range(d)] for _ in range(hkv)]
                    k = _tensor(sub, hkv, lk, d, 1.0, klass, tie_base=base)
                else:
                    k = _tensor(sub, hkv, lk, d, big, klass)
                v = _tensor(sub, hkv, lk, dv, 1.0, "normal")
                inputs = {"q": q, "k": k, "v": v}
                expected = attend(q, k, v, p)
                if _ok(expected):
                    out.append({"case": f"{klass}-{hq}x{hkv}-{lq}x{lk}-{d}x{dv}", "class": klass, "order": order,
                                "inputs": inputs, "expected": {"out": expected}, "out_shape": [hq, lq, dv]})
                    break
    return out

"""Test helper: renders public attention parameters as a standalone NumPy float64 module with run(q, k, v) for judge feasibility and decoy tests on batch C."""

TEMPLATE = '''import numpy as np

P = {params!r}


def run(q, k, v):
    q = q.astype(np.float64); k = k.astype(np.float64); v = v.astype(np.float64)
    hq, lq, d = q.shape
    hkv, lk, dv = v.shape
    g = hq // hkv
    idx = np.arange(hq) % hkv if P["grouping"] == "interleaved" else np.arange(hq) // g
    kk = k[idx]
    vv = v[idx]
    scale = 1.0 / np.sqrt(d) if P["scale"] == "rsqrt_d" else float(P["scale"])
    s = np.einsum("hid,hjd->hij", q, kk) * scale
    if P["softcap"] is not None:
        s = P["softcap"] * np.tanh(s / P["softcap"])
    off = lk - lq if P["align"] == "bottom_right" else 0
    i = np.arange(lq)[:, None] + off
    j = np.arange(lk)[None, :]
    if P["mask"] == "none":
        allow = np.ones((lq, lk), bool)
    elif P["mask"] == "causal":
        allow = j <= i
    elif P["mask"] == "window":
        allow = np.abs(j - i) < P["window"]
    else:
        allow = (j <= i) & (j > i - P["window"])
    s = np.where(allow[None], s, -np.inf)
    m = s.max(axis=-1, keepdims=True)
    empty = ~allow.any(axis=-1)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(s - m)
    z = e.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.einsum("hij,hjc->hic", e / z, vv)
    fill = np.nan if P["masked"] == "nan" else 0.0
    out[:, empty, :] = fill
    return {{"out": out.astype(np.float32)}}
'''


def render(params):
    return TEMPLATE.format(params=params)

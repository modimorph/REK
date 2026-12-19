"""Gated MLA CPU probe: explicit float64 K/V reference versus absorbed float32 latent causal attention with a shared unrotated NoPE key slice and a sigmoid output gate, plus a black-box gate-type probe; main() writes results/mla-probe.json."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ATOL = 2e-6
RTOL = 2e-5
GATE_MODES = ("channel", "head", "none")
RATIO_FLOOR = 1e-3
CLASSIFY_EPS = 1e-9
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "mla-probe.json"


@dataclass(frozen=True)
class Dims:
    tokens: int = 7
    model: int = 16
    heads: int = 2
    latent: int = 8
    content: int = 6
    shared: int = 4
    value: int = 5

    @property
    def channels(self) -> int:
        return self.heads * self.value


def gate_columns(dims: Dims, mode: str) -> int:
    return {"channel": dims.channels, "head": dims.heads, "none": 0}[mode]


def make_weights(dims: Dims, gate_mode: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def draw(fan: int, *shape: int) -> np.ndarray:
        return rng.standard_normal(shape) / np.sqrt(fan)

    return {
        "wq": draw(dims.model, dims.model, dims.heads, dims.content),
        "wqs": draw(dims.model, dims.model, dims.heads, dims.shared),
        "wdkv": draw(dims.model, dims.model, dims.latent),
        "wks": draw(dims.model, dims.model, dims.shared),
        "wuk": draw(dims.latent, dims.heads, dims.latent, dims.content),
        "wuv": draw(dims.latent, dims.heads, dims.latent, dims.value),
        "wg": draw(dims.model, dims.model, gate_columns(dims, gate_mode)),
        "wo": draw(dims.channels, dims.channels, dims.model),
    }


def make_inputs(dims: Dims, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((dims.tokens, dims.model))


def public_weights(weights: dict) -> dict:
    return {k: v for k, v in weights.items() if k != "wg"}


def cast(weights: dict, dtype) -> dict:
    return {k: np.asarray(v, dtype=dtype) for k, v in weights.items()}


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def softmax(s: np.ndarray) -> np.ndarray:
    shifted = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def gate_values(x: np.ndarray, wg, mode: str, dims: Dims) -> np.ndarray:
    if mode == "none":
        return np.ones((x.shape[0], dims.channels), dtype=x.dtype)
    g = sigmoid(x @ wg)
    if mode == "channel":
        return g
    if mode == "head":
        return np.repeat(g, dims.value, axis=1)
    raise ValueError(f"unknown gate mode {mode}")


def causal_mask(rows: int, cols: int, row_offset: int = 0) -> np.ndarray:
    r = np.arange(rows)[:, None] + row_offset
    c = np.arange(cols)[None, :]
    return c > r


def projections(x: np.ndarray, w: dict) -> tuple:
    q = np.einsum("td,dhc->thc", x, w["wq"])
    qs = np.einsum("td,dhs->ths", x, w["wqs"])
    return q, qs, x @ w["wdkv"], x @ w["wks"]


def finish(o: np.ndarray, x: np.ndarray, w: dict, mode: str, dims: Dims) -> dict:
    gated = o * gate_values(x, w.get("wg"), mode, dims)
    return {"attn": o, "gated": gated, "out": gated @ w["wo"]}


def explicit_reference(x: np.ndarray, weights: dict, mode: str, dims: Dims) -> dict:
    x = np.asarray(x, dtype=np.float64)
    w = cast(weights, np.float64)
    q, qs, c, ks = projections(x, w)
    scale = 1.0 / np.sqrt(dims.content + dims.shared)
    mask = causal_mask(x.shape[0], x.shape[0])
    heads = []
    for h in range(dims.heads):
        k = c @ w["wuk"][h]
        v = c @ w["wuv"][h]
        s = (q[:, h] @ k.T + qs[:, h] @ ks.T) * scale
        heads.append(softmax(np.where(mask, -np.inf, s)) @ v)
    return finish(np.concatenate(heads, axis=1), x, w, mode, dims)


def absorbed_scores(q_row, qs_row, c, ks, wuk_h, scale, use_shared: bool):
    q_lat = q_row @ wuk_h.T
    s = q_lat @ c.T
    if use_shared:
        s = s + qs_row @ ks.T
    return s * scale


def absorbed_prefill(x, weights, mode, dims, dtype=np.float32, use_shared=True) -> dict:
    x = np.asarray(x, dtype=dtype)
    w = cast(weights, dtype)
    q, qs, c, ks = projections(x, w)
    scale = dtype(1.0 / np.sqrt(dims.content + dims.shared))
    mask = causal_mask(x.shape[0], x.shape[0])
    heads = []
    for h in range(dims.heads):
        s = absorbed_scores(q[:, h], qs[:, h], c, ks, w["wuk"][h], scale, use_shared)
        p = softmax(np.where(mask, dtype(-np.inf), s))
        heads.append((p @ c) @ w["wuv"][h])
    return finish(np.concatenate(heads, axis=1), x, w, mode, dims)


def absorbed_decode(x, weights, mode, dims, dtype=np.float32, cache_shift=0) -> dict:
    x = np.asarray(x, dtype=dtype)
    w = cast(weights, dtype)
    q, qs, c, ks = projections(x, w)
    scale = dtype(1.0 / np.sqrt(dims.content + dims.shared))
    rows = []
    for t in range(x.shape[0]):
        end = min(t + 1 + cache_shift, x.shape[0])
        head_rows = []
        for h in range(dims.heads):
            s = absorbed_scores(q[t:t + 1, h], qs[t:t + 1, h], c[:end], ks[:end], w["wuk"][h], scale, True)
            head_rows.append((softmax(s) @ c[:end]) @ w["wuv"][h])
        rows.append(np.concatenate(head_rows, axis=1))
    return finish(np.concatenate(rows, axis=0), x, w, mode, dims)


def compare(candidate: np.ndarray, reference: np.ndarray) -> dict:
    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    err = np.abs(cand - ref)
    bound = ATOL + RTOL * np.abs(ref)
    return {
        "max_abs_error": float(np.max(err)),
        "max_error_over_bound": float(np.max(err / bound)),
        "passed": bool(np.all(err <= bound)),
        "elements": int(err.size),
    }


def gate_ratios(box, public: dict, dims: Dims, xs: list) -> np.ndarray:
    blocks = []
    for x in xs:
        z = box(x)
        o = explicit_reference(x, public, "none", dims)["attn"]
        blocks.append(np.where(np.abs(o) > RATIO_FLOOR, z / np.where(o == 0, 1.0, o), np.nan))
    return np.concatenate(blocks, axis=0)


def classify_gate(ratios: np.ndarray, dims: Dims) -> str:
    if np.nanmax(np.abs(ratios - 1.0)) < CLASSIFY_EPS:
        return "none"
    per_head = ratios.reshape(ratios.shape[0], dims.heads, dims.value)
    spread = np.nanmax(per_head, axis=2) - np.nanmin(per_head, axis=2)
    return "head" if np.nanmax(spread) < CLASSIFY_EPS else "channel"


def logit(r: np.ndarray) -> np.ndarray:
    r = np.clip(r, 1e-12, 1 - 1e-12)
    return np.log(r / (1 - r))


def least_squares(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    valid = np.isfinite(target)
    return np.linalg.lstsq(features[valid], target[valid], rcond=None)[0]


def fit_gate(xs: list, ratios: np.ndarray, hypothesis: str, dims: Dims):
    if hypothesis == "none":
        return None
    features = np.concatenate(xs, axis=0)
    logits = logit(ratios)
    if hypothesis == "channel":
        cols = [least_squares(features, logits[:, j]) for j in range(dims.channels)]
    else:
        per_head = logits.reshape(logits.shape[0], dims.heads, dims.value)
        with np.errstate(all="ignore"):
            means = np.nanmean(per_head, axis=2)
        cols = [least_squares(features, means[:, h]) for h in range(dims.heads)]
    return np.stack(cols, axis=1)


def predict_gated(x, public: dict, wg_fit, hypothesis: str, dims: Dims) -> np.ndarray:
    o = explicit_reference(x, public, "none", dims)["attn"]
    return o * gate_values(np.asarray(x, dtype=np.float64), wg_fit, hypothesis, dims)


def make_black_box(weights: dict, mode: str, dims: Dims):
    hidden = dict(weights)

    def box(x):
        return explicit_reference(x, hidden, mode, dims)["gated"]

    return box


def probe_case(name, true_mode, dims, seed, forced_hypothesis=None, expected_pass=True) -> dict:
    weights = make_weights(dims, true_mode, seed)
    box = make_black_box(weights, true_mode, dims)
    public = public_weights(weights)
    probe_xs = [make_inputs(dims, seed + 100 + i) for i in range(4)]
    heldout_xs = [make_inputs(dims, seed + 900 + i) for i in range(3)]
    inferred = classify_gate(gate_ratios(box, public, dims, probe_xs), dims)
    hypothesis = forced_hypothesis or inferred
    wg_fit = fit_gate(probe_xs, gate_ratios(box, public, dims, probe_xs), hypothesis, dims)
    pred = np.concatenate([predict_gated(x, public, wg_fit, hypothesis, dims) for x in heldout_xs])
    truth = np.concatenate([box(x) for x in heldout_xs])
    result = compare(pred, truth)
    classification_ok = inferred == true_mode
    return {
        "name": name,
        "kind": "black_box_probe_heldout",
        "true_gate": true_mode,
        "inferred_gate": inferred,
        "hypothesis_used": hypothesis,
        "classification_ok": classification_ok,
        **result,
        "expected_pass": expected_pass,
        "ok": classification_ok and result["passed"] == expected_pass,
    }


def numeric_case(name, kind, candidate, reference, expected_pass=True, **extra) -> dict:
    result = compare(candidate, reference)
    return {"name": name, "kind": kind, **extra, **result, "expected_pass": expected_pass,
            "ok": result["passed"] == expected_pass}


def future_invariance_case(dims: Dims, seed: int) -> dict:
    weights = make_weights(dims, "channel", seed)
    x = make_inputs(dims, seed + 1)
    cut = dims.tokens // 2
    perturbed = x.copy()
    perturbed[cut + 1:] += make_inputs(dims, seed + 2)[cut + 1:] * 3.0
    ref = explicit_reference(x, weights, "channel", dims)["out"][: cut + 1]
    got = absorbed_prefill(perturbed, weights, "channel", dims)["out"][: cut + 1]
    return numeric_case("causal_future_invariance", "causal", got, ref, prefix_tokens=cut + 1)


def run_cases(dims: Dims = Dims(), seed: int = 7) -> list:
    cases = []
    for i, mode in enumerate(GATE_MODES):
        w = make_weights(dims, mode, seed + 10 * i)
        x = make_inputs(dims, seed + 10 * i + 1)
        ref = explicit_reference(x, w, mode, dims)["out"]
        cases.append(numeric_case(f"prefill_{mode}_gate", "prefill", absorbed_prefill(x, w, mode, dims)["out"], ref, gate=mode))
    w = make_weights(dims, "channel", seed + 50)
    x = make_inputs(dims, seed + 51)
    ref = explicit_reference(x, w, "channel", dims)["out"]
    cases.append(numeric_case("decode_channel_gate_aligned", "decode", absorbed_decode(x, w, "channel", dims)["out"], ref, gate="channel"))
    cases.append(numeric_case("decode_cache_shift_negative", "decode_negative", absorbed_decode(x, w, "channel", dims, cache_shift=1)["out"], ref, expected_pass=False, gate="channel", cache_shift=1))
    cases.append(numeric_case("wrong_gate_none_negative", "gate_negative", absorbed_prefill(x, w, "none", dims)["out"], ref, expected_pass=False, gate="channel", applied_gate="none"))
    head_w = dict(w, wg=w["wg"][:, : dims.heads])
    cases.append(numeric_case("wrong_gate_head_negative", "gate_negative", absorbed_prefill(x, head_w, "head", dims)["out"], ref, expected_pass=False, gate="channel", applied_gate="head"))
    cases.append(numeric_case("shared_key_dropped_negative", "shared_key_negative", absorbed_prefill(x, w, "channel", dims, use_shared=False)["out"], ref, expected_pass=False, gate="channel"))
    cases.append(future_invariance_case(dims, seed + 60))
    cases.append(probe_case("probe_channel_gate", "channel", dims, seed + 70))
    cases.append(probe_case("probe_head_gate", "head", dims, seed + 80))
    cases.append(probe_case("probe_no_gate_negative_control", "none", dims, seed + 90))
    cases.append(probe_case("probe_wrong_hypothesis_negative", "channel", dims, seed + 70, forced_hypothesis="head", expected_pass=False))
    return cases


def build_report(dims: Dims = Dims(), seed: int = 7) -> dict:
    cases = run_cases(dims, seed)
    return {
        "experiment": "rek-gated-mla-cpu-probe",
        "source_note": "Absorbed MLA with an extra shared unrotated NoPE key slice, modelled on the public Kimi modeling_kimi_linear.py and the Kimi paper NoPE section; dims are reduced and synthetic.",
        "execution": "CPU numpy only; candidate float32, reference float64. No Etched or other accelerator execution is claimed.",
        "tolerance": {"rule": "abs(candidate - reference) <= atol + rtol * abs(reference), elementwise", "atol": ATOL, "rtol": RTOL},
        "dims": asdict(dims),
        "seed": seed,
        "probe_assumption": "Black box returns the gated attention output before the output projection; attention weights are public, gate weights hidden.",
        "cases": cases,
        "all_ok": all(c["ok"] for c in cases),
    }


def main(out_path=None) -> int:
    out = Path(out_path) if out_path else DEFAULT_OUT
    report = build_report()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for c in report["cases"]:
        print(f"{c['name']}: max_abs_error={c['max_abs_error']:.3e} passed={c['passed']} expected={c['expected_pass']} ok={c['ok']}")
    print(f"wrote {out} all_ok={report['all_ok']}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))

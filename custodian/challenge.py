"""Creates final and development challenges: private manifest with commitment, and the public challenge file with shuffled opaque IDs."""
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from rek.contracts import (
    CONTRACT,
    EPS_MAX,
    EPS_MIN,
    FAMILIES,
    NORM_FAMILIES,
    PROTO_REV,
    canonical_json,
    framed_digest,
    loads_strict,
)

from custodian.manifest import MANIFEST_NAME, SALT_NAME, write_private
from custodian.reference import FUNCTIONS, PARAM_NAMES
from custodian.streams import stream

CONTROLS = ("reverse", "affine", "square", "gain_norm")
CHALLENGE_SCHEMA = "rek.challenge/1"
MANIFEST_SCHEMA = "rek.task_manifest/1"
COMMITMENT_KIND = "rek.task_commitment"


def commitment_of(salt: bytes, manifest: dict) -> str:
    return framed_digest(COMMITMENT_KIND, [salt, canonical_json(manifest)])


def _loguniform(rng, lo, hi, closed_high):
    v = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    v = max(v, lo)
    if closed_high:
        return min(v, hi)
    while v >= hi:
        v = math.nextafter(v, 0.0)
    return v


def _control_params(name, rng):
    if name == "affine":
        return {"slope": float(rng.uniform(0.5, 1.5)), "offset": float(rng.uniform(0.2, 0.8))}
    if name == "gain_norm":
        return {"gain": float(rng.uniform(1.3, 1.8)), "epsilon": _loguniform(rng, EPS_MIN, EPS_MAX, True)}
    return {}


def _final_entries(entropy):
    entries = []
    for fam in NORM_FAMILIES:
        low = _loguniform(stream(entropy, f"param/{fam}/low"), EPS_MIN, 1e-5, False)
        high = _loguniform(stream(entropy, f"param/{fam}/high"), 1e-5, EPS_MAX, True)
        entries.append({"kind": "supported", "name": fam, "params": {"epsilon": low}})
        entries.append({"kind": "supported", "name": fam, "params": {"epsilon": high}})
    for fam in FAMILIES:
        if fam not in NORM_FAMILIES:
            entries.append({"kind": "supported", "name": fam, "params": {}})
    for name in CONTROLS:
        entries.append({"kind": "control", "name": name, "params": _control_params(name, stream(entropy, f"param/control/{name}"))})
    return entries


def _check_params(name, params):
    if set(params) != set(PARAM_NAMES[name]):
        raise ValueError(f"parameters for {name} must be {PARAM_NAMES[name]}")
    for k, v in params.items():
        if type(v) is not float or not math.isfinite(v):
            raise ValueError("parameters must be finite floats")
    if "epsilon" in params and not (EPS_MIN <= params["epsilon"] <= EPS_MAX):
        raise ValueError("epsilon outside protocol bounds")


def _dev_entries(entropy, cases):
    entries = []
    for i, case in enumerate(cases):
        if isinstance(case, str):
            case = {"control": case} if case in CONTROLS else {"family": case}
        if set(case) - {"family", "control", "params"} or len(set(case) & {"family", "control"}) != 1:
            raise ValueError("case needs exactly one of family or control, optional params")
        kind = "supported" if "family" in case else "control"
        name = case.get("family") or case.get("control")
        if name not in FUNCTIONS or (kind == "supported") != (name in FAMILIES):
            raise ValueError(f"unknown {kind} {name!r}")
        rng = stream(entropy, f"dev/{i}")
        params = case.get("params")
        if params is None:
            if name in NORM_FAMILIES:
                params = {"epsilon": _loguniform(rng, EPS_MIN, EPS_MAX, True)}
            else:
                params = _control_params(name, rng)
        params = {k: float(v) if type(v) is int else v for k, v in params.items()}
        _check_params(name, params)
        entries.append({"kind": kind, "name": name, "params": params, "case_index": i})
    return entries


def _assemble(private_dir, public_dir, entries, entropy, salt, mode, extra):
    private_dir, public_dir = Path(private_dir), Path(public_dir)
    if (private_dir / MANIFEST_NAME).exists():
        raise FileExistsError("private manifest already exists; one evaluation per commitment")
    private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_dir, 0o700)
    public_dir.mkdir(parents=True, exist_ok=True)
    id_rng = stream(entropy, "ids")
    ids = []
    while len(ids) < len(entries):
        tid = id_rng.bytes(8).hex()
        if tid not in ids:
            ids.append(tid)
    perm = stream(entropy, "assign").permutation(len(entries))
    targets = {ids[j]: entries[int(perm[j])] for j in range(len(entries))}
    order = [ids[int(k)] for k in stream(entropy, "present").permutation(len(ids))]
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "mode": mode,
        "protocol_rev": PROTO_REV,
        "entropy": entropy.hex(),
        "targets": targets,
        "order": order,
    }
    manifest.update(extra)
    manifest = loads_strict(canonical_json(manifest))
    commitment = commitment_of(salt, manifest)
    write_private(private_dir / SALT_NAME, salt.hex().encode())
    write_private(private_dir / MANIFEST_NAME, canonical_json(manifest))
    public = {
        "schema": CHALLENGE_SCHEMA,
        "commitment": commitment,
        "ids": order,
        "contract": CONTRACT.to_json(),
        "protocol_rev": PROTO_REV,
        "mode": mode,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "worker": [".venv/bin/python", "-I", "custodian/oracle_worker.py", "--run-id", private_dir.name],
    }
    (public_dir / "challenge.json").write_text(json.dumps(public, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return public


def create_final(private_dir, public_dir, entropy=None):
    entropy = os.urandom(32) if entropy is None else bytes(entropy)
    if len(entropy) != 32:
        raise ValueError("entropy must be 32 bytes")
    return _assemble(private_dir, public_dir, _final_entries(entropy), entropy, os.urandom(32), "final", {})


def create_dev(private_dir, public_dir, cases, seed):
    entropy = hashlib.sha256(b"rek.dev.entropy|" + str(seed).encode()).digest()
    salt = hashlib.sha256(b"rek.dev.salt|" + str(seed).encode()).digest()
    return _assemble(private_dir, public_dir, _dev_entries(entropy, list(cases)), entropy, salt, "development", {"seed": seed})

"""Single-use v2 judge: checks batch and code commitments, preflights the interpreter, runs each identified solver module in a sandboxed fresh interpreter on secret holdouts, scores with fixed denominators and writes write-once results."""
from __future__ import annotations

import argparse
import selectors
import signal
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import attention  # noqa: E402
import codecommit  # noqa: E402
import holdout  # noqa: E402
import store  # noqa: E402
from wire import canonical_json, f32_from_bytes, f32_to_bytes, loads_strict, sha256_hex, to_f32  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ATOL = 2e-5
RTOL = 2e-4
TIMEOUT_S = 120.0
PRED_KEYS = {"target_id", "status", "expression", "cpu_module", "queries_used"}
MODULE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}\.py$")
EXIT_PREFLIGHT = 3
EXIT_JUDGE_ERROR = 6
EXIT_USED = 7
MAX_STREAM = 64 * 1024 * 1024
MAX_JSON_DEPTH = 8


class JudgeError(RuntimeError):
    pass


def resolve_python(flag=None):
    if flag:
        return flag, "flag"
    env = os.environ.get("REK_JUDGE_PYTHON")
    if env:
        return env, "env"
    return sys.executable, "judge_process"


def default_python():
    return resolve_python()[0]


def public_interpreter(interp, source):
    return {"source": source, "path_sha256": sha256_hex(os.path.abspath(interp["python"]).encode()),
            "numpy": interp["numpy"]}


def read_denied_paths(secret_root):
    home = os.path.realpath(os.path.expanduser("~"))
    paths = [secret_root, os.path.join(home, ".claude"), "/private/tmp", "/private/var/folders",
             os.path.realpath(os.path.join(HERE, "..", "tests"))]
    return [os.path.realpath(p) for p in paths]


def sandbox_profile(secret_root, workdir):
    deny = "".join(f'(deny file-read* (subpath "{p}"))' for p in read_denied_paths(secret_root))
    return (
        "(version 1)(allow default)(deny network*)(deny process-fork)(deny signal)(allow signal (target self))"
        + deny
        + f'(allow file-read* (subpath "{workdir}"))'
        + f'(allow file-read* (literal "{os.path.realpath(os.path.join(HERE, "judge_child.py"))}"))'
        + "(deny file-write*)"
        + f'(allow file-write* (subpath "{workdir}"))'
        + '(allow file-write* (literal "/dev/null"))'
    )


def flatten_shape(v):
    if isinstance(v, list) and v and isinstance(v[0], list):
        parts = [flatten_shape(sub) for sub in v]
        return [t for flat, _ in parts for t in flat], [len(v)] + parts[0][1]
    return list(v), [len(v)]


def out_shape_of(case):
    if "out_shape" in case:
        return case["out_shape"]
    return [len(case["inputs"]["x"]), len(case["inputs"]["x"][0])]


def write_cases(path, cases, outputs):
    with open(path, "wb") as f:
        for c in cases:
            descs, chunks = [], []
            for name in c["order"]:
                v = c["inputs"][name]
                flat, shape = flatten_shape(v)
                data = f32_to_bytes(flat)
                descs.append({"name": name, "shape": shape})
                chunks.append(data)
            body = b"".join(chunks)
            hb = json.dumps({"case": c["case"], "inputs": descs, "outputs": outputs, "byte_count": len(body)}).encode()
            f.write(struct.pack(">I", len(hb)) + hb + body)


def json_depth_ok(raw):
    depth = 0
    for ch in raw:
        if ch in (91, 123):
            depth += 1
            if depth > MAX_JSON_DEPTH:
                return False
        elif ch in (93, 125):
            depth -= 1
    return True


def parse_stream(data):
    frames = []
    pos = 0
    while pos < len(data):
        if pos + 4 > len(data):
            raise JudgeError("truncated")
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        pos += 4
        if n > 65536 or pos + n > len(data):
            raise JudgeError("truncated")
        raw = data[pos:pos + n]
        if not json_depth_ok(raw):
            raise JudgeError("too deep")
        try:
            h = json.loads(raw)
        except (ValueError, RecursionError) as e:
            raise JudgeError("bad json") from e
        pos += n
        if not isinstance(h, dict) or type(h.get("byte_count")) is not int or h["byte_count"] < 0:
            raise JudgeError("bad frame")
        if pos + h["byte_count"] > len(data):
            raise JudgeError("truncated")
        frames.append((h, data[pos:pos + h["byte_count"]]))
        pos += h["byte_count"]
    return frames


def compare_case(case, rec, outputs):
    h, body = rec
    if set(h) == {"case", "error", "byte_count"} and h["byte_count"] == 0:
        return "exception"
    if set(h) != {"case", "outputs", "byte_count"} or not isinstance(h["outputs"], list):
        return "bad_record"
    shape = out_shape_of(case)
    cells = 1
    for n in shape:
        cells *= n
    cell_bytes = 4 * cells
    if len(h["outputs"]) != len(outputs) or h["byte_count"] != cell_bytes * len(outputs) or len(body) != h["byte_count"]:
        return "size_mismatch"
    pos = 0
    for name, d in zip(outputs, h["outputs"]):
        if not isinstance(d, dict) or d.get("name") != name or d.get("shape") != shape or d.get("byte_count") != cell_bytes:
            return "shape_mismatch"
        vals = f32_from_bytes(body[pos:pos + cell_bytes])
        pos += cell_bytes
        exp, _ = flatten_shape(case["expected"][name])
        if len(vals) != len(exp) or len(vals) != cells:
            return "size_mismatch"
        for a, e in zip(vals, exp):
            if e != e:
                if a == a:
                    return "nan_mismatch"
                continue
            if a != a or a in (float("inf"), float("-inf")):
                return "nonfinite"
            ef = to_f32(e)
            if abs(a - ef) > ATOL + RTOL * abs(ef):
                return "numeric_mismatch"
    return "pass"


def read_capped(proc):
    deadline = time.monotonic() + TIMEOUT_S
    buf = bytearray()
    fd = proc.stdout.fileno()
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    status = "ok"
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                status = "timeout"
                break
            if not sel.select(timeout=min(left, 1.0)):
                continue
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            buf += chunk
            if len(buf) > MAX_STREAM:
                status = "stream_cap"
                break
    finally:
        sel.close()
    if status != "ok":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        buf = buf[:MAX_STREAM]
    return status, bytes(buf)


TRACK_PATH = None


def track(rec):
    if TRACK_PATH is None:
        return
    fd = os.open(TRACK_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, json.dumps(rec).encode() + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)


def process_start(pid):
    try:
        r = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, timeout=10,
                           env={"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = r.stdout.decode("ascii", "replace").strip()
    return out or None


def cleanup_orphans(track_path):
    killed, removed = 0, 0
    if not os.path.exists(track_path):
        return killed, removed
    with open(track_path) as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    tmp_root = os.path.realpath(tempfile.gettempdir())
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        pid, start = rec.get("pid"), rec.get("start")
        if isinstance(pid, int) and start and process_start(pid) == start:
            try:
                os.killpg(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass
        work = rec.get("workdir")
        if isinstance(work, str):
            real = os.path.realpath(work)
            if os.path.basename(real).startswith("rekv2judge-") and os.path.dirname(real) == tmp_root and os.path.isdir(real):
                shutil.rmtree(real, ignore_errors=True)
                removed += 1
    return killed, removed


def run_child(module_src, cases, outputs, python, secret_root):
    if not shutil.which("sandbox-exec"):
        raise JudgeError("sandbox-exec unavailable")
    work = os.path.realpath(tempfile.mkdtemp(prefix="rekv2judge-"))
    try:
        mod = os.path.join(work, "solver_module.py")
        shutil.copyfile(module_src, mod)
        cpath = os.path.join(work, "cases.bin")
        write_cases(cpath, cases, outputs)
        cmd = ["sandbox-exec", "-p", sandbox_profile(secret_root, work),
               python, "-I", "-B", os.path.join(HERE, "judge_child.py"), mod, cpath]
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "LANG": "C"}
        track({"workdir": work})
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        track({"pid": proc.pid, "start": process_start(proc.pid)})
        status, data = read_capped(proc)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        return status, data
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate_stream(cases, outputs, status, data):
    try:
        frames = parse_stream(data)
    except Exception:
        return {c["case"]: "bad_stream" for c in cases}
    if not frames or set(frames[0][0]) != {"hello", "numpy", "byte_count"}:
        return {c["case"]: "no_output" for c in cases}
    body = frames[1:]
    complete = len(body) == len(cases) + 1 and body[-1][0] == {"done": True, "byte_count": 0}
    verdicts = {}
    for i, c in enumerate(cases):
        if i >= len(body) or body[i][0].get("case") != c["case"]:
            verdicts[c["case"]] = "missing_or_out_of_order"
            continue
        verdicts[c["case"]] = compare_case(c, body[i], outputs) if complete else "incomplete_stream"
    return verdicts


def cases_for(target):
    if target.get("kind") == "attn":
        return attention.cases(target)
    return holdout.cases(target)


def run_module(target, module_src, python, secret_root):
    cases = cases_for(target)
    outputs = list(target["contract"]["outputs"])
    status, data = run_child(module_src, cases, outputs, python, secret_root)
    verdicts = evaluate_stream(cases, outputs, status, data)
    passed = sum(v == "pass" for v in verdicts.values())
    fails = sorted({v for v in verdicts.values() if v != "pass"})
    return {"run_status": status, "cases_total": len(cases), "cases_passed": passed, "fail_kinds": fails,
            "pass": status == "ok" and passed == len(cases) and len(cases) > 0}


CANARY_SRC = "def run(**inputs):\n    return {k: inputs['x'] for k in ('out', 'residual')}\n"


def preflight(python, secret_root):
    if not python or not os.path.exists(python):
        raise JudgeError("no solver interpreter")
    case = {"case": "canary", "order": ["x"], "inputs": {"x": [[0.5, -1.25, 3.0]]},
            "expected": {"out": [[0.5, -1.25, 3.0]], "residual": [[0.5, -1.25, 3.0]]}}
    work = tempfile.mkdtemp(prefix="rekv2canary-")
    try:
        src = os.path.join(work, "canary.py")
        with open(src, "w") as f:
            f.write(CANARY_SRC)
        status, data = run_child(src, [case], ["out", "residual"], python, secret_root)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    frames = parse_stream(data) if data else []
    if status != "ok" or not frames or "numpy" not in frames[0][0]:
        raise JudgeError("interpreter failed the canary (numpy missing or child broken)")
    if evaluate_stream([case], ["out", "residual"], status, data)["canary"] != "pass":
        raise JudgeError("interpreter failed the canary")
    return {"python": os.path.abspath(python), "numpy": frames[0][0]["numpy"]}


def load_prediction(pred_dir, tid):
    path = os.path.join(pred_dir, f"{tid}.json")
    if not os.path.isfile(path) or os.path.islink(path):
        return None, "missing"
    try:
        with open(path, "rb") as f:
            p = loads_strict(f.read())
    except Exception:
        return None, "invalid"
    if not isinstance(p, dict) or set(p) != PRED_KEYS or p["target_id"] != tid:
        return None, "invalid"
    if p["status"] not in ("identified", "abstained") or type(p["queries_used"]) is not int or p["queries_used"] < 0:
        return None, "invalid"
    if p["status"] == "identified":
        if not isinstance(p["expression"], str) or not isinstance(p["cpu_module"], str) or not MODULE_RE.match(p["cpu_module"]):
            return None, "invalid"
        mpath = os.path.join(pred_dir, p["cpu_module"])
        if not os.path.isfile(mpath) or os.path.islink(mpath):
            return None, "invalid"
    return p, "ok"


def predictions_digest(pred_dir):
    items = []
    for name in sorted(os.listdir(pred_dir)):
        path = os.path.join(pred_dir, name)
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, "rb") as f:
                items.append([name, sha256_hex(f.read())])
    return sha256_hex(canonical_json(items))


def oracle_queries(batch, tid, root):
    path = os.path.join(root, "state", batch, f"{tid}.json")
    if not os.path.exists(path):
        return 0
    return store.read_json(path)["queries"]


def check_commitments(batch, root, public_dir):
    name = "commitments_attn.json" if batch in store.ATTN_BATCHES else "commitments.json"
    with open(os.path.join(public_dir, name), "rb") as f:
        committed = loads_strict(f.read())["batches"][batch]
    actual = store.commitment(batch, root)
    if actual != committed:
        raise SystemExit("commitment mismatch")
    code = codecommit.check(public_dir, {"atol": ATOL, "rtol": RTOL})
    if batch not in ("dev", "attn_dev") and code["root_path_sha256"] != codecommit.root_digest(root):
        raise SystemExit("secret root differs from the committed root")
    return actual, code["digest"]


def judge(batch, pred_dir, python, root=None, public_dir=None):
    root = root or store.secrets_root()
    public_dir = public_dir or os.path.join(HERE, "public")
    secret = store.load_secret(batch, root)
    actual, code_digest = check_commitments(batch, root, public_dir)
    per = []
    for t in secret["targets"]:
        pred, why = load_prediction(pred_dir, t["id"])
        rec = {"target_id": t["id"], "class": t["class"], "oracle_queries": oracle_queries(batch, t["id"], root)}
        if pred is None:
            rec.update({"status": why, "outcome": why})
        else:
            rec["status"] = pred["status"]
            rec["queries_used_claimed"] = pred["queries_used"]
            if pred["status"] == "abstained":
                rec["outcome"] = "abstained_correct" if t["class"] == "negative" else "missed"
            elif t["class"] == "negative":
                rec["outcome"] = "false_accept"
            else:
                try:
                    r = run_module(t, os.path.join(pred_dir, pred["cpu_module"]), python, root)
                except Exception as e:
                    r = {"run_status": "judge_error", "error_class": type(e).__name__, "pass": False}
                rec.update(r)
                rec["outcome"] = "recovered" if r["pass"] else "wrong"
        per.append(rec)
    n_sup = sum(t["class"] == "supported" for t in secret["targets"])
    n_neg = sum(t["class"] == "negative" for t in secret["targets"])
    count = lambda o: sum(r["outcome"] == o for r in per)
    summary = {
        "batch": batch, "commitment": actual, "code_commitment": code_digest, "n_supported": n_sup, "n_negative": n_neg,
        "recovered": count("recovered"), "recovery": count("recovered") / n_sup,
        "abstained_correct": count("abstained_correct"), "correct_abstention": count("abstained_correct") / n_neg,
        "false_accepts": count("false_accept"), "wrong_identifications": count("wrong"),
        "missed": count("missed"), "missing_or_invalid": count("missing") + count("invalid"),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
    }
    return {"schema": "rek.v2.judgement/1", "summary": summary, "targets": per}


def claim_alive(claim):
    pid = claim.get("judge_pid")
    if not isinstance(pid, int):
        return False
    start = process_start(pid)
    if start is None:
        return False
    recorded = claim.get("judge_start")
    return recorded is None or recorded == start


def recover_dead_claim(root, batch, out):
    rdir = os.path.join(root, "receipts")
    claim_path = os.path.join(rdir, f"judge-{batch}.claim.json")
    result_path = os.path.join(rdir, f"judge-{batch}.result.json")
    if not os.path.exists(claim_path) or os.path.exists(result_path):
        return None
    claim = store.read_json(claim_path)
    if claim_alive(claim):
        print(f"batch {batch} judgement in progress (pid {claim.get('judge_pid')})", file=sys.stderr)
        return EXIT_USED
    killed, removed = cleanup_orphans(os.path.join(rdir, f"judge-{batch}.children.jsonl"))
    result = {"schema": "rek.v2.judgement/1", "judge_error": "judge_died_after_claim", "claim": claim,
              "orphans_killed": killed, "workdirs_removed": removed}
    data = canonical_json(result)
    store.write_once(os.path.join(root, "results", f"judge-{batch}.json"), data)
    store.write_once(result_path, canonical_json({"sha256": sha256_hex(data), "utc": claim.get("utc"), "judge_error": True}))
    store.write_once(os.path.realpath(out), data)
    print(f"batch {batch}: earlier judge died after its claim; recorded judge_error, no second judgement", file=sys.stderr)
    return EXIT_USED


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=None)
    ap.add_argument("--public-dir", default=None)
    a = ap.parse_args(argv)
    batch = store.check_batch(a.batch)
    root = store.secrets_root()
    public_dir = a.public_dir or os.path.join(HERE, "public")
    pred_dir = os.path.realpath(a.predictions)
    if os.path.exists(a.out):
        print("out exists; results are write-once", file=sys.stderr)
        return EXIT_USED
    if not os.path.isdir(pred_dir) or os.path.islink(a.predictions):
        print("predictions folder missing", file=sys.stderr)
        return EXIT_PREFLIGHT
    try:
        _, code_digest = check_commitments(batch, root, public_dir)
        python, source = resolve_python(a.python)
        interp = preflight(python, root)
    except (JudgeError, OSError, ValueError, SystemExit) as e:
        print(f"preflight failed: {e}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if batch not in ("dev", "attn_dev"):
        recovered = recover_dead_claim(root, batch, a.out)
        if recovered is not None:
            return recovered
    claim = {"batch": batch, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "judge_pid": os.getpid(), "judge_start": process_start(os.getpid()),
             "predictions_digest": predictions_digest(pred_dir), "code_commitment": code_digest,
             "root_path_sha256": codecommit.root_digest(root), "interpreter": public_interpreter(interp, source)}
    if batch not in ("dev", "attn_dev"):
        try:
            store.write_once(os.path.join(root, "receipts", f"judge-{batch}.claim.json"), canonical_json(claim))
        except FileExistsError:
            print(f"batch {batch} already judged; evaluation is single-use", file=sys.stderr)
            return EXIT_USED
    global TRACK_PATH
    if batch not in ("dev", "attn_dev"):
        TRACK_PATH = os.path.join(root, "receipts", f"judge-{batch}.children.jsonl")
    try:
        result = judge(batch, pred_dir, interp["python"], root, public_dir)
        code = 0
    except BaseException as e:
        result = {"schema": "rek.v2.judgement/1", "judge_error": type(e).__name__}
        code = EXIT_JUDGE_ERROR
    finally:
        TRACK_PATH = None
    result["claim"] = claim
    data = canonical_json(result)
    if batch not in ("dev", "attn_dev"):
        store.write_once(os.path.join(root, "results", f"judge-{batch}.json"), data)
        store.write_once(os.path.join(root, "receipts", f"judge-{batch}.result.json"), canonical_json({"sha256": sha256_hex(data), "utc": claim["utc"], "judge_error": code != 0}))
    store.write_once(os.path.realpath(a.out), data)
    print(json.dumps(result.get("summary", {"judge_error": result.get("judge_error")}), indent=1, sort_keys=True))
    print("result_sha256", sha256_hex(data))
    return code


if __name__ == "__main__":
    sys.exit(main())

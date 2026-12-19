"""Sandboxed child for the v2 judge: moves its result stream to a private pipe fd, loads one solver module, runs every holdout case and streams length-prefixed float32 frames to the parent."""
import importlib.util
import json
import os
import struct
import sys


def read_cases(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        pos += 4
        header = json.loads(data[pos:pos + n])
        pos += n
        payload = data[pos:pos + header["byte_count"]]
        pos += header["byte_count"]
        yield header, payload


def emit(fd, rec, body=b""):
    rec["byte_count"] = len(body)
    hb = json.dumps(rec).encode()
    data = struct.pack(">I", len(hb)) + hb + body
    while data:
        data = data[os.write(fd, data):]


def main():
    out_fd = os.dup(1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 1)
    os.dup2(null, 2)
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")
    import numpy as np
    module_path, cases_path = sys.argv[1:3]
    emit(out_fd, {"hello": "rek.v2.child/1", "numpy": np.__version__})
    spec = importlib.util.spec_from_file_location("solver_module", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for header, payload in read_cases(cases_path):
        kwargs = {}
        pos = 0
        for t in header["inputs"]:
            n = 4 * int(np.prod(t["shape"]))
            kwargs[t["name"]] = np.frombuffer(payload[pos:pos + n], dtype="<f4").reshape(t["shape"]).copy()
            pos += n
        try:
            res = mod.run(**kwargs)
            outs, body = [], b""
            for name in header["outputs"]:
                a = res[name]
                if not isinstance(a, np.ndarray) or a.dtype != np.float32:
                    raise TypeError("bad output")
                a = np.ascontiguousarray(a, dtype="<f4")
                outs.append({"name": name, "shape": list(a.shape), "byte_count": a.nbytes})
                body += a.tobytes()
            emit(out_fd, {"case": header["case"], "outputs": outs}, body)
        except Exception:
            emit(out_fd, {"case": header["case"], "error": "exception"})
    emit(out_fd, {"done": True})
    os.close(out_fd)


if __name__ == "__main__":
    main()

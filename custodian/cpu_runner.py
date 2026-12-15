"""Standalone runner executed under python -I: loads an emitted module, runs run(x) on each stored input and records outputs and input mutation."""
import importlib.util
import json
import sys

import numpy as np


def main(module_path, in_npz, out_npz, meta_path):
    meta = {"fatal": None, "errors": {}, "unchanged": {}}
    outs = {}
    try:
        spec = importlib.util.spec_from_file_location("emitted_module", module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        entry = mod.run
    except BaseException as exc:
        meta["fatal"] = type(exc).__name__
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        return 3
    with np.load(in_npz) as data:
        for key in data.files:
            x = data[key]
            before = x.tobytes()
            xin = x.copy()
            try:
                y = entry(xin)
            except BaseException as exc:
                meta["errors"][key] = type(exc).__name__
                continue
            meta["unchanged"][key] = xin.tobytes() == before
            if isinstance(y, np.ndarray):
                outs[key] = y
            else:
                meta["errors"][key] = "not_an_array"
    np.savez(out_npz, **outs)
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))

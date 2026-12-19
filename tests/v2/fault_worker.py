"""Fault-injecting rek.proto/2 worker for solver robustness tests: wraps the dev oracle and misbehaves on the first target by mode."""
import sys
import time

from rek.v2.dev_oracle import DevOracle
from rek.v2.proto import PROTO2, read_frame, write_frame


def main(mode: str, bad: str) -> int:
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    oracle = DevOracle()
    while True:
        try:
            h, payload = read_frame(stdin)
        except EOFError:
            return 0
        if h.get("target_id") == bad:
            if mode == "describe_reject" and h.get("op") == "describe":
                write_frame(stdout, {"rev": PROTO2, "status": "error", "request_id": h["request_id"], "error": "rejected", "byte_count": 0})
                continue
            if mode == "crash" and h.get("op") == "query":
                return 3
            if mode == "hang" and h.get("op") == "query":
                time.sleep(3600)
        resp, body = oracle.handle(h, payload)
        write_frame(stdout, resp, body)
        if h.get("op") == "close":
            return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))

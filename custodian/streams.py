"""Deterministic independent random streams derived from private entropy and a label."""
import hashlib

import numpy as np


def stream(entropy: bytes, label: str) -> np.random.Generator:
    digest = hashlib.sha256(entropy + b"|" + label.encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "big"))))

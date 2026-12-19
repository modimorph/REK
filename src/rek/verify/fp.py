"""Float32 bit-pattern domains and ULP measurement against a float64 reference value."""
from __future__ import annotations

import numpy as np

FLT_EMIN = -126
FLT_MANT = 23
U32 = 2.0 ** -24
U64 = 2.0 ** -53

DOMAINS = ("float32_all", "float16_all", "bfloat16_all")


def bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bits.astype(np.uint32)).view(np.float32)


def f32_to_bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.astype(np.float32)).view(np.uint32)


def domain_size(domain: str) -> int:
    if domain == "float32_all":
        return 1 << 32
    if domain in ("float16_all", "bfloat16_all"):
        return 1 << 16
    raise ValueError(f"unknown domain {domain!r}")


def domain_values(domain: str, start: int, stop: int) -> np.ndarray:
    idx = np.arange(start, stop, dtype=np.uint64)
    if domain == "float32_all":
        return bits_to_f32(idx.astype(np.uint32))
    if domain == "bfloat16_all":
        return bits_to_f32((idx << np.uint64(16)).astype(np.uint32))
    if domain == "float16_all":
        with np.errstate(invalid="ignore"):
            return idx.astype(np.uint16).view(np.float16).astype(np.float32)
    raise ValueError(f"unknown domain {domain!r}")


def ulp32(ref: np.ndarray) -> np.ndarray:
    mag = np.abs(ref)
    _, exp = np.frexp(mag)
    e = np.maximum(exp.astype(np.int64) - 1, FLT_EMIN)
    out = np.ldexp(1.0, (e - FLT_MANT).astype(np.int32))
    return np.where(mag == 0.0, 2.0 ** (FLT_EMIN - FLT_MANT), out)


def ulp_error(out32: np.ndarray, ref64: np.ndarray) -> np.ndarray:
    return np.abs(out32.astype(np.float64) - ref64) / ulp32(ref64)

"""Attention semantics spec for T8: the family of float32 attention variants the black-box identifier searches."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

CAUSAL_KINDS = ("none", "top_left", "bottom_right")
EMPTY_ROW_KINDS = ("nan", "zero", "uniform")


@dataclass(frozen=True)
class AttnSpec:
    heads_q: int
    heads_kv: int
    head_dim: int
    scale: float
    softcap: float | None = None
    causal: str = "none"
    window: int | None = None
    empty_rows: str = "nan"
    head_map: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.causal not in CAUSAL_KINDS:
            raise ValueError(f"causal must be one of {CAUSAL_KINDS}")
        if self.empty_rows not in EMPTY_ROW_KINDS:
            raise ValueError(f"empty_rows must be one of {EMPTY_ROW_KINDS}")
        if self.window is not None and (self.causal == "none" or self.window < 1):
            raise ValueError("window needs a causal mask and window >= 1")
        if self.softcap is not None and not self.softcap > 0:
            raise ValueError("softcap must be positive or None")
        if not self.head_map:
            object.__setattr__(self, "head_map", grouped_map(self.heads_q, self.heads_kv))
        if len(self.head_map) != self.heads_q or any(not 0 <= g < self.heads_kv for g in self.head_map):
            raise ValueError("head_map must map every query head to a kv head")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["head_map"] = list(self.head_map)
        return d

    @staticmethod
    def from_dict(d: dict) -> "AttnSpec":
        d = dict(d)
        d["head_map"] = tuple(d.get("head_map") or ())
        return AttnSpec(**d)


def grouped_map(heads_q: int, heads_kv: int) -> tuple[int, ...]:
    group = heads_q // heads_kv
    return tuple(h // group for h in range(heads_q))


def tiled_map(heads_q: int, heads_kv: int) -> tuple[int, ...]:
    return tuple(h % heads_kv for h in range(heads_q))


def head_map_label(head_map: tuple[int, ...], heads_kv: int) -> str:
    heads_q = len(head_map)
    if heads_q % heads_kv:
        return "custom"
    is_grouped = tuple(head_map) == grouped_map(heads_q, heads_kv)
    is_tiled = tuple(head_map) == tiled_map(heads_q, heads_kv)
    if is_grouped and is_tiled:
        return "mha" if heads_q == heads_kv else "mqa"
    if is_grouped:
        return "gqa_grouped"
    if is_tiled:
        return "gqa_tiled"
    return "custom"


def default_scale(head_dim: int) -> float:
    return 1.0 / math.sqrt(head_dim)


def diagonal_offset(causal: str, lq: int, lk: int) -> int:
    return lk - lq if causal == "bottom_right" else 0

"""Block-diagonal LD matrix containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LDBlock:
    block_id: str
    variant_ids: tuple[str, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        m = len(self.variant_ids)
        if self.matrix.shape != (m, m):
            raise ValueError(f"LDBlock {self.block_id}: matrix shape {self.matrix.shape} != ({m}, {m}).")


@dataclass(frozen=True)
class BlockDiagonalLD:
    blocks: tuple[LDBlock, ...]

    @property
    def total_variants(self) -> int:
        return sum(len(b.variant_ids) for b in self.blocks)

    def block_labels(self) -> np.ndarray:
        labels: list[int] = []
        for idx, b in enumerate(self.blocks):
            labels.extend([idx] * len(b.variant_ids))
        return np.array(labels, dtype=int)

    def to_dense(self) -> np.ndarray:
        n = self.total_variants
        out = np.zeros((n, n), dtype=float)
        offset = 0
        for b in self.blocks:
            k = len(b.variant_ids)
            out[offset : offset + k, offset : offset + k] = b.matrix
            offset += k
        return out

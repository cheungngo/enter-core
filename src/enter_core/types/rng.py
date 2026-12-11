"""Explicit random-number generator discipline and SeedSequence lineage (ADR-009)."""

from __future__ import annotations

import numpy as np


def require_rng(rng: np.random.Generator | None) -> np.random.Generator:
    """Enforce that stochastic functions receive an explicit np.random.Generator."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "Stochastic functions require an explicit np.random.Generator (no default seed). "
            f"Got {type(rng).__name__}."
        )
    return rng


def seed_lineage(rng: np.random.Generator) -> tuple[int, ...]:
    """Extract deterministic integer lineage from a Generator's BitGenerator SeedSequence."""
    bg = rng.bit_generator
    ss = getattr(bg, "seed_seq", None)
    if ss is None:
        return ()
    entropy = getattr(ss, "entropy", None)
    spawn_key = tuple(int(x) for x in getattr(ss, "spawn_key", ()))
    if isinstance(entropy, int):
        return (int(entropy),) + spawn_key
    if isinstance(entropy, (tuple, list)):
        return tuple(int(x) for x in entropy) + spawn_key
    return spawn_key


def spawn_rngs(rng: np.random.Generator, n: int) -> list[np.random.Generator]:
    """Spawn n independent child Generators via SeedSequence.spawn."""
    require_rng(rng)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return []
    ss = getattr(rng.bit_generator, "seed_seq", None)
    if ss is None:
        # Fallback: derive a fresh SeedSequence from the parent generator
        seed_int = int(rng.integers(0, 2**63 - 1))
        ss = np.random.SeedSequence(seed_int)
    children = ss.spawn(n)
    return [np.random.default_rng(child) for child in children]

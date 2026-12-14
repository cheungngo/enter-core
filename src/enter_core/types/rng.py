"""Explicit random-number generator discipline, SeedSequence lineage, and named streams (ADR-009, ADR-015)."""

from __future__ import annotations

import hashlib
from enum import Enum

import numpy as np


class RandomStreamPolicy(str, Enum):
    """Explicit statistical randomization policy."""

    INDEPENDENT_NAMED = "independent_named"
    SYNCHRONIZED_RESAMPLING = "synchronized_resampling"
    SHARED_EXPERIMENT = "shared_experiment"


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
        seed_int = int(rng.integers(0, 2**63 - 1))
        ss = np.random.SeedSequence(seed_int)
    children = ss.spawn(n)
    return [np.random.default_rng(child) for child in children]


def named_rng(
    master_seed: int,
    *,
    analysis_id: str,
    method_id: str,
    hypothesis_id: str = "",
    replicate_id: int = 0,
    stream_purpose: str = "default",
    policy: RandomStreamPolicy = RandomStreamPolicy.INDEPENDENT_NAMED,
) -> np.random.Generator:
    """Derive a deterministic, order-independent Generator from a named stream identity (EC-087)."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise TypeError(f"master_seed must be an int, got {type(master_seed).__name__}")
    key = (
        f"enter_core:rng:v1|{master_seed}|{policy.value}|"
        f"{analysis_id}|{method_id}|{hypothesis_id}|{int(replicate_id)}|{stream_purpose}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:16], "big")
    return np.random.default_rng(np.random.SeedSequence(entropy))

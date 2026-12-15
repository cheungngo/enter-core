"""Explicit ExecutionMode and scientific execution policy enforcement (enter-core v1.1.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from enter_core.provenance.origin import (
    EvidenceOrigin,
    is_empirical_origin,
    is_empirical_promotable,
)


class ExecutionMode(str, Enum):
    """Explicit execution context separating empirical inference from benchmarks and simulation."""

    EMPIRICAL_STRICT = "EMPIRICAL_STRICT"
    EMPIRICAL_EXPLORATORY = "EMPIRICAL_EXPLORATORY"
    BENCHMARK = "BENCHMARK"
    SIMULATION = "SIMULATION"
    UNIT_TEST = "UNIT_TEST"


class ExecutionPolicyViolation(RuntimeError):
    """Raised when an operation violates the active ExecutionMode scientific contract."""


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """Declarative capability matrix for a given ExecutionMode."""

    mode: ExecutionMode
    allow_empirical_inputs: bool
    allow_statistical_bootstrap: bool
    allow_synthetic_replacement: bool
    allow_benchmark_fallback: bool
    allow_unverified_cache_promotion: bool
    allow_empirical_certification: bool


EXECUTION_POLICIES: dict[ExecutionMode, ExecutionPolicy] = {
    ExecutionMode.EMPIRICAL_STRICT: ExecutionPolicy(
        mode=ExecutionMode.EMPIRICAL_STRICT,
        allow_empirical_inputs=True,
        allow_statistical_bootstrap=True,
        allow_synthetic_replacement=False,
        allow_benchmark_fallback=False,
        allow_unverified_cache_promotion=False,
        allow_empirical_certification=True,
    ),
    ExecutionMode.EMPIRICAL_EXPLORATORY: ExecutionPolicy(
        mode=ExecutionMode.EMPIRICAL_EXPLORATORY,
        allow_empirical_inputs=True,
        allow_statistical_bootstrap=True,
        allow_synthetic_replacement=False,
        allow_benchmark_fallback=False,
        allow_unverified_cache_promotion=False,
        allow_empirical_certification=False,
    ),
    ExecutionMode.BENCHMARK: ExecutionPolicy(
        mode=ExecutionMode.BENCHMARK,
        allow_empirical_inputs=True,
        allow_statistical_bootstrap=True,
        allow_synthetic_replacement=True,
        allow_benchmark_fallback=True,
        allow_unverified_cache_promotion=False,
        allow_empirical_certification=False,
    ),
    ExecutionMode.SIMULATION: ExecutionPolicy(
        mode=ExecutionMode.SIMULATION,
        allow_empirical_inputs=True,
        allow_statistical_bootstrap=True,
        allow_synthetic_replacement=True,
        allow_benchmark_fallback=True,
        allow_unverified_cache_promotion=False,
        allow_empirical_certification=False,
    ),
    ExecutionMode.UNIT_TEST: ExecutionPolicy(
        mode=ExecutionMode.UNIT_TEST,
        allow_empirical_inputs=True,
        allow_statistical_bootstrap=True,
        allow_synthetic_replacement=True,
        allow_benchmark_fallback=True,
        allow_unverified_cache_promotion=False,
        allow_empirical_certification=False,
    ),
}


def get_execution_policy(mode: ExecutionMode) -> ExecutionPolicy:
    """Return the immutable ExecutionPolicy for *mode*."""
    return EXECUTION_POLICIES[mode]


def check_execution_allowed(
    mode: ExecutionMode,
    origin: EvidenceOrigin,
    *,
    for_promotion: bool = False,
    raise_on_violation: bool = True,
) -> bool:
    """Validate whether *origin* is admissible under *mode* (and optionally for certification).

    Note: network availability (e.g., ``allow_live=True``) is strictly orthogonal to
    data provenance and never authorizes promotion of non-empirical lineage.
    """
    policy = EXECUTION_POLICIES[mode]
    reason: str | None = None

    if origin in {EvidenceOrigin.SIMULATED, EvidenceOrigin.SYNTHETIC, EvidenceOrigin.HYBRID}:
        if not policy.allow_synthetic_replacement:
            reason = f"Origin {origin.value} is forbidden in execution mode {mode.value}."
    elif origin == EvidenceOrigin.CURATED_BENCHMARK:
        if not policy.allow_benchmark_fallback:
            reason = f"CURATED_BENCHMARK fallback is forbidden in execution mode {mode.value}."
    elif origin in {EvidenceOrigin.UNVERIFIED_CACHE, EvidenceOrigin.UNKNOWN}:
        if for_promotion:
            reason = f"Origin {origin.value} cannot be promoted to empirical certification."

    if for_promotion and reason is None:
        if not policy.allow_empirical_certification:
            reason = f"Empirical certification is disabled in execution mode {mode.value}."
        elif not is_empirical_promotable(origin):
            reason = f"Empirical promotion requires empirical lineage; got {origin.value}."
        elif not is_empirical_origin(origin):
            reason = f"Origin {origin.value} is not verified empirical lineage."

    if reason is not None:
        if raise_on_violation:
            raise ExecutionPolicyViolation(reason)
        return False
    return True

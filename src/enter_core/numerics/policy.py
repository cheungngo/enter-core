"""Canonical numerical policy, compute budget, covariance uncertainty contracts, and display formatting.

Implements EC-063, EC-064, EC-067, ADR-007, and ADR-024.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from enter_core.types.lifted import Lifted


@dataclass(frozen=True, slots=True)
class NumericalPolicy:
    """Central numerical policy separating floating-point, statistical, and policy tolerances."""

    precision: str = "float64"
    rank_tolerance: float | None = None
    symmetry_tolerance: float = 1e-10
    probability_tolerance: float = 1e-12
    convergence_tolerance: float = 1e-8
    allow_regularization: bool = False
    record_conditioning: bool = True
    preserve_raw_values: bool = True
    internal_rounding: bool = False


DEFAULT_NUMERICAL_POLICY = NumericalPolicy()


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    """Explicit computational resource budget preventing silent model switching (EC-044)."""

    maximum_memory_bytes: int = 1_000_000_000  # 1 GB default
    maximum_dense_dimension: int = 10_000
    maximum_exact_configurations: int = 4_096
    worker_count: int = 1
    allow_approximation: bool = False
    deterministic_execution: bool = True

    def check_dense_matrix(self, dim: int) -> bool:
        """Return True if an (dim x dim) FP64 matrix fits within this ComputeBudget."""
        est_bytes = 8 * int(dim) * int(dim)
        return dim <= self.maximum_dense_dimension and est_bytes <= self.maximum_memory_bytes


class CovarianceUncertaintyKind(str, Enum):
    """Typed provenance distinguishing empirical diagnostics from formal covariance bounds (ADR-024)."""

    UNKNOWN = "unknown"
    ORACLE_ERROR = "oracle_error"
    EMPIRICAL_DIAGNOSTIC = "empirical_diagnostic"
    BOOTSTRAP_ESTIMATE = "bootstrap_estimate"
    CALIBRATED_CONFIDENCE_BOUND = "calibrated_confidence_bound"
    THEORETICAL_BOUND = "theoretical_bound"


@dataclass(frozen=True, slots=True)
class OperatorNormBound:
    """Formal record for a covariance operator-norm uncertainty bound (EC-067)."""

    value: float
    confidence_level: float | None
    estimator_id: str
    assumptions: tuple[str, ...]
    calibration_reference: str | None
    kind: CovarianceUncertaintyKind

    def __post_init__(self) -> None:
        if not math.isfinite(self.value) or self.value < 0.0:
            raise ValueError(f"OperatorNormBound.value must be finite and >= 0, got {self.value!r}")
        if self.confidence_level is not None and not (0.0 < self.confidence_level < 1.0):
            raise ValueError(f"confidence_level must lie in (0, 1), got {self.confidence_level!r}")
        object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))


# Presentation-only formatting helpers (never used inside statistical estimators, EC-064)
def format_estimate(val: float | Lifted[float], *, digits: int = 4) -> str:
    if isinstance(val, Lifted):
        if val.is_missing:
            return f"MISSING({','.join(sorted(r.value for r in val.reasons))})"
        val = float(val.unwrap())
    if not math.isfinite(val):
        return "NON_FINITE"
    return f"{val:.{digits}f}"


def format_probability(val: float | Lifted[float], *, digits: int = 4) -> str:
    if isinstance(val, Lifted):
        if val.is_missing:
            return f"MISSING({','.join(sorted(r.value for r in val.reasons))})"
        val = float(val.unwrap())
    if not math.isfinite(val):
        return "NON_FINITE"
    if 0.0 < val < 10.0 ** (-digits):
        return f"{val:.{max(2, digits - 1)}e}"
    return f"{val:.{digits}f}"


def format_correlation(val: float | Lifted[float], *, digits: int = 4) -> str:
    return format_estimate(val, digits=digits)


def format_interval(lo: float | Lifted[float], hi: float | Lifted[float], *, digits: int = 4) -> str:
    return f"[{format_estimate(lo, digits=digits)}, {format_estimate(hi, digits=digits)}]"


def format_diagnostic(name: str, val: float | Lifted[float], *, digits: int = 4) -> str:
    return f"{name}={format_estimate(val, digits=digits)}"

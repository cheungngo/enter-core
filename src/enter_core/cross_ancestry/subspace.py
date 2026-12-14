"""Multi-axis subspace effective rank (Gavish-Donoho), fragmentation entropy & calibrated r — Layer 3.

Implements EC-025, EC-026, EC-027, EC-059, EC-060, EC-061, and EC-028:
- Distinguishes unavailable rank (Lifted.missing) from observed rank zero (EC-025).
- Reports algebraic, numerical, threshold, stable, and entropy ranks distinctly.
- Explicit EntropyNormalization modes (FULL_DIMENSION, POSITIVE_SUPPORT, UNNORMALIZED) (EC-026).
- Preserves raw and bounded deattenuated correlation with boundary_exceeded flag (EC-027).
- Full float64 precision (zero internal rounding).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason


class EntropyNormalization(str, Enum):
    """Explicit normalization convention for spectrum fragmentation entropy (EC-026)."""

    FULL_DIMENSION = "full_dimension"
    POSITIVE_SUPPORT = "positive_support"
    UNNORMALIZED = "unnormalized"


@dataclass(frozen=True)
class SubspaceRankOut:
    """Gavish-Donoho optimal singular-value threshold effective rank and spectrum diagnostics."""

    effective_rank: int
    n_rows: int
    n_cols: int
    omega_beta: float
    sigma_threshold: float
    top_variance_explained: float
    fragmentation_entropy: Lifted[float]
    bar_increment: int = BAR_INCREMENT
    effective_rank_lifted: Lifted[int] = Lifted.missing(MissingReason.NOT_EVALUATED)
    algebraic_rank: Lifted[int] = Lifted.missing(MissingReason.NOT_EVALUATED)
    numerical_rank: Lifted[int] = Lifted.missing(MissingReason.NOT_EVALUATED)
    stable_rank: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    entropy_rank: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    status: str = "OK"


@dataclass(frozen=True, slots=True)
class DeattenuationResult:
    """Detailed reliability-deattenuated correlation preserving raw out-of-bounds values (EC-027)."""

    observed_r: float
    reliability_x: float
    reliability_y: float
    corrected_r_raw: Lifted[float]
    corrected_r_bounded: Lifted[float]
    boundary_exceeded: bool
    interpretation_status: str


@claim("ANCESTRY.FRAGMENTATION_ENTROPY")
def normalized_fragmentation_entropy(
    weights: np.ndarray,
    *,
    normalization: EntropyNormalization = EntropyNormalization.FULL_DIMENSION,
) -> Lifted[float]:
    """Shannon fragmentation entropy for a non-negative spectrum (full float64 precision).

    Rejects negative or non-finite components rather than silently deleting them (EC-026).
    Zero components contribute ``0 log 0 = 0`` and remain in the normalization dimension
    under ``FULL_DIMENSION``, whereas ``POSITIVE_SUPPORT`` normalizes by ``log(K_pos)``.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    if not np.all(np.isfinite(w)):
        return Lifted.missing(MissingReason.NON_FINITE)
    if np.any(w < 0.0):
        return Lifted.missing(MissingReason.INVALID_INPUT)

    tot = float(np.sum(w))
    if tot <= 0.0:
        return Lifted.missing(MissingReason.ZERO_VARIANCE)

    pos = w[w > 0.0]
    p = pos / tot
    h_raw = -float(np.sum(p * np.log(p)))

    if normalization is EntropyNormalization.UNNORMALIZED:
        return Lifted.of(h_raw)
    if normalization is EntropyNormalization.POSITIVE_SUPPORT:
        if pos.size < 2:
            return Lifted.missing(MissingReason.UNDERPOWERED)
        return Lifted.of(h_raw / math.log(float(pos.size)))
    return Lifted.of(h_raw / math.log(float(w.size)))


@claim("ANCESTRY.GAVISH_DONOHO_RANK")
def gavish_donoho_effective_rank(matrix: np.ndarray) -> SubspaceRankOut:
    """Estimate effective rank via Gavish-Donoho (2014) optimal singular-value hard threshold.

    Distinguishes invalid/degenerate inputs (``effective_rank_lifted = Lifted.missing``)
    from valid observed rank zero (EC-025).
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) < 2 or not np.all(np.isfinite(X)):
        reason = MissingReason.NON_FINITE if (X.size > 0 and not np.all(np.isfinite(X))) else MissingReason.DEGENERATE_GEOMETRY
        miss_f = Lifted.missing(reason)
        miss_i = Lifted.missing(reason)
        return SubspaceRankOut(
            effective_rank=0,
            n_rows=int(X.shape[0]) if X.ndim >= 1 else 0,
            n_cols=int(X.shape[1]) if X.ndim >= 2 else 0,
            omega_beta=float("nan"),
            sigma_threshold=float("nan"),
            top_variance_explained=float("nan"),
            fragmentation_entropy=miss_f,
            bar_increment=BAR_INCREMENT,
            effective_rank_lifted=miss_i,
            algebraic_rank=miss_i,
            numerical_rank=miss_i,
            stable_rank=miss_f,
            entropy_rank=miss_f,
            status="INVALID_INPUT",
        )

    m, n = X.shape
    beta = float(min(m, n)) / float(max(m, n))
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    svals = np.linalg.svd(X, compute_uv=False)
    s_med = float(np.median(svals))
    thr = omega * s_med
    eff_rank = int(np.sum(svals > thr))
    alg_rank = int(np.sum(svals > 0.0))
    num_tol = float(max(m, n) * np.finfo(np.float64).eps * (svals[0] if svals.size else 1.0))
    num_rank = int(np.sum(svals > num_tol))
    var = np.square(svals)
    tot_var = float(np.sum(var))
    top_var = float(var[0] / tot_var) if tot_var > 0.0 else 0.0
    stable_rk = Lifted.of(float(tot_var / var[0])) if var[0] > 0.0 else Lifted.of(0.0)
    ent = normalized_fragmentation_entropy(var, normalization=EntropyNormalization.FULL_DIMENSION)
    ent_raw = normalized_fragmentation_entropy(var, normalization=EntropyNormalization.UNNORMALIZED)
    ent_rk = Lifted.of(math.exp(ent_raw.unwrap())) if not ent_raw.is_missing else Lifted.missing(MissingReason.ZERO_VARIANCE)

    return SubspaceRankOut(
        effective_rank=eff_rank,
        n_rows=m,
        n_cols=n,
        omega_beta=omega,
        sigma_threshold=thr,
        top_variance_explained=top_var,
        fragmentation_entropy=ent,
        bar_increment=BAR_INCREMENT,
        effective_rank_lifted=Lifted.of_int(eff_rank),
        algebraic_rank=Lifted.of_int(alg_rank),
        numerical_rank=Lifted.of_int(num_rank),
        stable_rank=stable_rk,
        entropy_rank=ent_rk,
        status="OK",
    )


def calibrated_deattenuated_r_detailed(
    r_obs: float,
    rel_x: float,
    rel_y: float,
    *,
    min_reliability: float = 0.05,
) -> DeattenuationResult:
    """Reliability-calibrated deattenuated correlation preserving raw and bounded values (EC-027)."""
    if not all(math.isfinite(v) for v in (r_obs, rel_x, rel_y, min_reliability)):
        miss = Lifted.missing(MissingReason.NON_FINITE)
        return DeattenuationResult(r_obs, rel_x, rel_y, miss, miss, False, "NON_FINITE")
    if not (-1.0 <= r_obs <= 1.0):
        miss = Lifted.missing(MissingReason.INVALID_CORRELATION)
        return DeattenuationResult(r_obs, rel_x, rel_y, miss, miss, False, "INVALID_CORRELATION")
    if not (0.0 < min_reliability <= 1.0):
        miss = Lifted.missing(MissingReason.INVALID_INPUT)
        return DeattenuationResult(r_obs, rel_x, rel_y, miss, miss, False, "INVALID_THRESHOLD")
    if rel_x < min_reliability or rel_y < min_reliability or rel_x > 1.0 or rel_y > 1.0:
        miss = Lifted.missing(MissingReason.UNDERPOWERED if (0.0 <= rel_x <= 1.0 and 0.0 <= rel_y <= 1.0) else MissingReason.INCOMPATIBLE_DOMAIN)
        return DeattenuationResult(r_obs, rel_x, rel_y, miss, miss, False, "RELIABILITY_OUT_OF_RANGE")

    raw_val = float(r_obs / math.sqrt(rel_x * rel_y))
    exceeded = abs(raw_val) > 1.0
    bounded = float(np.clip(raw_val, -1.0, 1.0))
    status = "BOUNDARY_EXCEEDED_CLIPPED" if exceeded else "IN_BOUNDS"
    return DeattenuationResult(
        observed_r=r_obs,
        reliability_x=rel_x,
        reliability_y=rel_y,
        corrected_r_raw=Lifted.of(raw_val),
        corrected_r_bounded=Lifted.of(bounded),
        boundary_exceeded=exceeded,
        interpretation_status=status,
    )


@claim("ANCESTRY.CALIBRATED_DEATTENUATED_R")
def calibrated_deattenuated_r(
    r_obs: float,
    rel_x: float,
    rel_y: float,
    *,
    min_reliability: float = 0.05,
) -> Lifted[float]:
    """Reliability-calibrated deattenuated correlation (bounded Lifted[float] compatibility API)."""
    return calibrated_deattenuated_r_detailed(
        r_obs, rel_x, rel_y, min_reliability=min_reliability
    ).corrected_r_bounded

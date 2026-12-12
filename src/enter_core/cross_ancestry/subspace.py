"""Multi-axis subspace effective rank (Gavish-Donoho), fragmentation entropy & calibrated r — Layer 3.

Promoted from Study 086SvDp2 v3.0 and Study 086SvD v3.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason


@dataclass(frozen=True)
class SubspaceRankOut:
    """Gavish-Donoho optimal singular-value threshold effective rank and fragmentation entropy."""

    effective_rank: int
    n_rows: int
    n_cols: int
    omega_beta: float
    sigma_threshold: float
    top_variance_explained: float
    fragmentation_entropy: Lifted[float]
    bar_increment: int = BAR_INCREMENT


@claim("ANCESTRY.FRAGMENTATION_ENTROPY")
def normalized_fragmentation_entropy(weights: np.ndarray) -> Lifted[float]:
    """Normalized Shannon entropy ``H / log(K)`` in ``[0, 1]`` for a non-negative spectrum."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    p = w / float(np.sum(w))
    h = -float(np.sum(p * np.log(p)))
    return Lifted.of(round(h / math.log(float(w.size)), 6))


@claim("ANCESTRY.GAVISH_DONOHO_RANK")
def gavish_donoho_effective_rank(matrix: np.ndarray) -> SubspaceRankOut:
    """Estimate effective rank via Gavish-Donoho (2014) optimal singular-value hard threshold."""
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) < 2 or not np.all(np.isfinite(X)):
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return SubspaceRankOut(0, int(X.shape[0]) if X.ndim >= 1 else 0, int(X.shape[1]) if X.ndim >= 2 else 0, 0.0, 0.0, 0.0, miss)

    m, n = X.shape
    beta = float(min(m, n)) / float(max(m, n))
    # Gavish & Donoho (2014) cubic approximation to omega(beta) for unknown noise level
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    svals = np.linalg.svd(X, compute_uv=False)
    s_med = float(np.median(svals))
    thr = omega * s_med
    eff_rank = int(np.sum(svals > thr))
    var = np.square(svals)
    tot_var = float(np.sum(var))
    top_var = round(float(var[0] / tot_var), 6) if tot_var > 1e-12 else 0.0
    ent = normalized_fragmentation_entropy(var)
    return SubspaceRankOut(
        effective_rank=eff_rank,
        n_rows=m,
        n_cols=n,
        omega_beta=round(omega, 5),
        sigma_threshold=round(thr, 5),
        top_variance_explained=top_var,
        fragmentation_entropy=ent,
        bar_increment=BAR_INCREMENT,
    )


@claim("ANCESTRY.CALIBRATED_DEATTENUATED_R")
def calibrated_deattenuated_r(
    r_obs: float,
    rel_x: float,
    rel_y: float,
    *,
    min_reliability: float = 0.05,
) -> Lifted[float]:
    """Reliability-calibrated deattenuated correlation ``clip(r_obs / sqrt(rel_x * rel_y), -1, 1)``."""
    if not all(math.isfinite(v) for v in (r_obs, rel_x, rel_y)):
        return Lifted.missing(MissingReason.NOT_EVALUATED)
    if rel_x < min_reliability or rel_y < min_reliability or rel_x > 1.0 or rel_y > 1.0:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    val = float(np.clip(r_obs / math.sqrt(rel_x * rel_y), -1.0, 1.0))
    return Lifted.of(round(val, 6))

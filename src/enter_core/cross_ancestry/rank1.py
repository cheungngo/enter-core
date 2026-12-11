"""Weighted rank-1 ALS factorization and parametric-bootstrap LRT (P2-Segre-NEC-A)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


@dataclass(frozen=True, slots=True)
class Rank1LRTOut:
    u: np.ndarray
    v: np.ndarray
    fitted: np.ndarray
    lrt_stat: float
    pvalue: PValue
    n_boot: int


def _weighted_rank1_als(
    B: np.ndarray, W: np.ndarray, *, max_iter: int = 100, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray, float]:
    """Minimize sum_{i,j} W_{ij} (B_{ij} - u_i v_j)^2 via alternating least squares."""
    u_svd, s_svd, vt_svd = np.linalg.svd(B, full_matrices=False)
    u = u_svd[:, 0] * np.sqrt(max(float(s_svd[0]), 1e-12))
    v = vt_svd[0, :] * np.sqrt(max(float(s_svd[0]), 1e-12))

    prev_loss = float("inf")
    for _ in range(max_iter):
        # Update u given v
        denom_u = np.sum(W * (v[None, :] ** 2), axis=1)
        num_u = np.sum(W * B * v[None, :], axis=1)
        u = np.where(denom_u > 1e-15, num_u / np.maximum(denom_u, 1e-15), 0.0)
        # Update v given u
        denom_v = np.sum(W * (u[:, None] ** 2), axis=0)
        num_v = np.sum(W * B * u[:, None], axis=0)
        v = np.where(denom_v > 1e-15, num_v / np.maximum(denom_v, 1e-15), 0.0)
        fitted = np.outer(u, v)
        loss = float(np.sum(W * ((B - fitted) ** 2)))
        if abs(prev_loss - loss) <= tol * max(1.0, prev_loss):
            break
        prev_loss = loss
    return u, v, prev_loss


@claim("CROSS_ANCESTRY.RANK1")
def rank1_lrt(
    effects: np.ndarray,
    ses: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = 200,
) -> Result[Rank1LRTOut]:
    """Test H0: E[effects] = u v^T (Segre rank-1 factorization) via weighted ALS + parametric bootstrap."""
    require_rng(rng)
    B = np.asarray(effects, dtype=float)
    S = np.asarray(ses, dtype=float)
    if B.ndim != 2 or B.shape != S.shape or min(B.shape) < 2:
        raise ValueError("effects and ses must be 2D arrays of identical shape >= (2, 2).")
    if np.any(S <= 0.0) or not np.all(np.isfinite(B)) or not np.all(np.isfinite(S)):
        raise ValueError("effects must be finite and ses must be finite and strictly positive.")

    W = 1.0 / (S ** 2)
    u, v, obs_stat = _weighted_rank1_als(B, W)
    fitted = np.outer(u, v)

    lineage = seed_lineage(rng)
    boot_stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        B_sim = fitted + rng.normal(0.0, 1.0, size=B.shape) * S
        _, _, stat_b = _weighted_rank1_als(B_sim, W)
        boot_stats[b] = stat_b

    p_val = (int(np.sum(boot_stats >= obs_stat)) + 1.0) / (n_boot + 1.0)
    entry = rank1_lrt.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=Rank1LRTOut(
            u=u,
            v=v,
            fitted=fitted,
            lrt_stat=obs_stat,
            pvalue=PValue.from_p(p_val, tail=Tail.UPPER),
            n_boot=n_boot,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.cross_ancestry.rank1.rank1_lrt",
            params={"shape": list(B.shape), "n_boot": n_boot},
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/cross_ancestry@1",
    )

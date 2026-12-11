"""Lanczos-free Chebyshev spectral screening for LD matrices (P1-Cheb-A / VPVNP-Tower-Cut-A)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class ChebyshevScreenOut:
    n_dim: int
    degree: int
    passband: tuple[float, float]
    max_gershgorin_upper: float
    min_gershgorin_lower: float
    chebyshev_indicator: float
    outside_passband: bool
    recommended_paving_lambda: float


@claim("LD.CHEBYSHEV_SCREEN")
def chebyshev_spectral_screen(
    ld_matrix: np.ndarray,
    *,
    lambda_min_target: float = 0.05,
    lambda_max_target: float | None = None,
    degree: int = 8,
    n_probes: int = 16,
    seed: int = 0,
) -> Result[ChebyshevScreenOut]:
    """Lanczos-free Chebyshev polynomial spectral passband screen (P1-Cheb-A).

    Uses only matrix-vector products (no full O(p^3) eigendecomposition) to evaluate
    whether the spectrum of a symmetric LD matrix R lies inside [lambda_min_target, lambda_max_target].
    Maps [lambda_min_target, lambda_max_target] to [-1, 1] and probes ||T_d(M) v||_2 / ||v||_2:
    if any eigenvalue lies outside the passband, |T_d(x)| > 1 grows exponentially in `degree`.
    """
    R = np.asarray(ld_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] == 0:
        raise ValueError("ld_matrix must be a non-empty square 2D matrix.")
    if not np.all(np.isfinite(R)):
        raise ValueError("ld_matrix must contain finite values.")
    if degree < 2:
        raise ValueError("degree must be >= 2.")
    if lambda_min_target <= 0.0:
        raise ValueError("lambda_min_target must be > 0.")

    R = 0.5 * (R + R.T)
    n = R.shape[0]
    diag = np.diag(R)
    off_abs = np.sum(np.abs(R), axis=1) - np.abs(diag)
    g_lo = float(np.min(diag - off_abs))
    g_hi = float(np.max(diag + off_abs))
    hi_target = float(lambda_max_target) if lambda_max_target is not None else max(g_hi, float(n))
    if hi_target <= lambda_min_target:
        raise ValueError("lambda_max_target must exceed lambda_min_target.")

    center = 0.5 * (hi_target + lambda_min_target)
    half_width = 0.5 * (hi_target - lambda_min_target)

    # Deterministic Rademacher probes via explicit local SeedSequence
    rng = np.random.default_rng(seed)
    probes = rng.choice([-1.0, 1.0], size=(n, max(1, n_probes)))
    probes /= np.linalg.norm(probes, axis=0, keepdims=True)

    # Evaluate T_d((R - center*I) / half_width) @ probes via 3-term recurrence
    def _apply_scaled(V: np.ndarray) -> np.ndarray:
        return (R @ V - center * V) / half_width

    T_prev = probes
    T_curr = _apply_scaled(probes)
    for _ in range(2, degree + 1):
        T_next = 2.0 * _apply_scaled(T_curr) - T_prev
        T_prev, T_curr = T_curr, T_next

    ratios = np.linalg.norm(T_curr, axis=0)
    max_ratio = float(np.max(ratios))
    outside = max_ratio > 1.0 + 1e-6

    # Suggest a minimal spectral paving lambda if Gershgorin lower bound or Chebyshev flags violation
    if not outside:
        rec_lam = 0.0
    else:
        deficit = max(0.0, lambda_min_target - g_lo)
        rec_lam = min(0.5, max(0.02, deficit / (1.0 + deficit)))

    flags: list[Flag] = []
    if outside:
        flags.append(
            Flag(
                FlagCode.SPECTRAL_OUTSIDE_PASSBAND,
                {
                    "chebyshev_indicator": max_ratio,
                    "degree": degree,
                    "recommended_paving_lambda": rec_lam,
                },
            )
        )

    entry = chebyshev_spectral_screen.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=ChebyshevScreenOut(
            n_dim=n,
            degree=degree,
            passband=(lambda_min_target, hi_target),
            max_gershgorin_upper=g_hi,
            min_gershgorin_lower=g_lo,
            chebyshev_indicator=max_ratio,
            outside_passband=outside,
            recommended_paving_lambda=rec_lam,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.ld.chebyshev.chebyshev_spectral_screen",
            params={
                "lambda_min_target": lambda_min_target,
                "lambda_max_target": hi_target,
                "degree": degree,
                "n_probes": n_probes,
            },
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/chebyshev_screen@1",
    )

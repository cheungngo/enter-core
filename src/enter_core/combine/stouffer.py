"""Correlated Stouffer, Weyl sensitivity interval, block-bootstrap operator-norm bound,
and manuscript diagnostics (Enter-BioInfo M2 prop:weyl, Enter-TWAS thm:eps-g, GRH-v9, Oai119/A).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.combine.acat import acat
from enter_core.numerics.psd import nearest_correlation_higham
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


@dataclass(frozen=True, slots=True)
class CorrelatedStoufferOut:
    z_combined: float | None
    pvalue: PValue
    directional: bool
    variance: float


@dataclass(frozen=True, slots=True)
class WeylStoufferOut:
    z_point: float | None
    z_interval: tuple[float, float] | None
    p_point: PValue
    p_interval: tuple[PValue, PValue]
    directional: bool
    sigma_op_bound: float
    bound_confidence_qb: float
    alpha: float
    unconditional_size_bound: float
    hs_op_gap_ratio: float | None


def gene_ld_sensitivity_eps(
    weights: Sequence[float] | np.ndarray,
    ld_matrix: np.ndarray,
    op_perturbation_b: float,
) -> float:
    """Enter-TWAS thm:eps-g: gene-specific variance sensitivity epsilon_g = b * ||w||_2^2 / (w^T R w)."""
    w = np.asarray(weights, dtype=float)
    R = np.asarray(ld_matrix, dtype=float)
    if op_perturbation_b < 0.0:
        raise ValueError("op_perturbation_b must be >= 0.")
    denom = float(w @ R @ w)
    if denom <= 0.0:
        return float("inf")
    return float(op_perturbation_b * float(np.dot(w, w)) / denom)


def hs_op_gap_diagnostic(delta_sigma: np.ndarray) -> float:
    """GRH-v9 Hilbert-Schmidt vs operator norm gap ratio ||Delta||_F / ||Delta||_op."""
    D = np.asarray(delta_sigma, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("delta_sigma must be a square 2D matrix.")
    op_norm = float(np.linalg.norm(D, ord=2))
    if op_norm == 0.0:
        return 1.0
    frob = float(np.linalg.norm(D, ord="fro"))
    return float(frob / op_norm)


def hellinger_covariance_stability(n_samples: int, dim_p: int) -> float:
    """Oai119/A finite-sample Hellinger stability scale sqrt(p / n) for empirical covariance."""
    if n_samples <= 0 or dim_p <= 0:
        raise ValueError("n_samples and dim_p must be positive integers.")
    return math.sqrt(dim_p / n_samples)


def estimate_sigma_op_bound_block_bootstrap(
    z_matrix: np.ndarray,
    *,
    blocks: Sequence[int] | np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 200,
    q_b: float = 0.95,
) -> tuple[float, tuple[int, ...]]:
    """Block-bootstrap upper quantile for ||Sigma_hat - Sigma||_op.

    Requires explicit LD block labels (`blocks`); row-iid resampling is disallowed.
    """
    require_rng(rng)
    Z = np.asarray(z_matrix, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 4:
        raise ValueError("z_matrix must be 2D with at least 4 rows.")
    blk = np.asarray(blocks)
    if blk.ndim != 1 or blk.shape[0] != Z.shape[0]:
        raise ValueError("blocks must be 1D with length matching z_matrix rows.")
    unique_blocks = np.unique(blk)
    if len(unique_blocks) < 2:
        raise ValueError("At least 2 distinct LD blocks are required for block bootstrap.")
    if len(unique_blocks) == Z.shape[0]:
        raise ValueError(
            "Every row is in its own singleton block (row-iid resampling); supply true LD blocks."
        )
    if not (0.5 <= q_b < 1.0):
        raise ValueError("q_b must lie in [0.5, 1.0).")

    base_corr = np.corrcoef(Z, rowvar=False)
    block_indices = [np.where(blk == b)[0] for b in unique_blocks]
    n_blocks = len(block_indices)
    norms = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[d] for d in drawn])
        boot_corr = np.corrcoef(Z[idx], rowvar=False)
        if not np.all(np.isfinite(boot_corr)):
            norms[i] = float(np.linalg.norm(base_corr, ord=2))
        else:
            norms[i] = float(np.linalg.norm(boot_corr - base_corr, ord=2))
    bound = float(np.quantile(norms, q_b))
    return bound, seed_lineage(rng)


@claim("COMBINE.STOUFFER_CORRELATED")
def correlated_stouffer(
    z_scores: Sequence[float],
    sigma: np.ndarray | None = None,
    weights: Sequence[float] | None = None,
) -> Result[CorrelatedStoufferOut]:
    """Correlated Stouffer z-combination with PSD repair and ACAT fallback on degenerate variance."""
    z = np.asarray(z_scores, dtype=float)
    if z.ndim != 1 or z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("z_scores must be a non-empty finite 1D sequence.")
    m = z.size
    w = np.ones(m, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (m,) or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, positive-sum matching z_scores.")

    flags: list[Flag] = []
    if sigma is None:
        S = np.eye(m, dtype=float)
        flags.append(Flag(FlagCode.UNBOUNDED_SIGMA, {"reason": "no_sigma_supplied_assumed_identity"}))
    else:
        S_raw = np.asarray(sigma, dtype=float)
        if S_raw.shape != (m, m):
            raise ValueError(f"sigma shape {S_raw.shape} does not match z_scores length {m}.")
        psd_res = nearest_correlation_higham(S_raw)
        S = psd_res.value.matrix
        flags.extend(psd_res.flags)

    var = float(w @ S @ w)
    entry = correlated_stouffer.__enter_claim__  # type: ignore[attr-defined]
    if var <= 1e-12:
        pvs = [PValue.from_z(float(zi), two_sided=True) for zi in z]
        ac = acat(pvs, weights=w)
        flags.append(Flag(FlagCode.ACAT_FALLBACK, {"variance": var}))
        return Result(
            value=CorrelatedStoufferOut(
                z_combined=None,
                pvalue=ac.value.pvalue,
                directional=False,
                variance=var,
            ),
            flags=tuple(flags),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.combine.stouffer.correlated_stouffer",
                params={"n_inputs": m, "fallback": "acat"},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/stouffer@1",
        )

    z_comb = float(np.dot(w, z) / math.sqrt(var))
    pv = PValue.from_z(z_comb, two_sided=True)
    return Result(
        value=CorrelatedStoufferOut(
            z_combined=z_comb,
            pvalue=pv,
            directional=True,
            variance=var,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.stouffer.correlated_stouffer",
            params={"n_inputs": m},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/stouffer@1",
    )


@claim("COMBINE.STOUFFER_WEYL")
def weyl_stouffer_interval(
    z_scores: Sequence[float],
    sigma_hat: np.ndarray,
    *,
    sigma_op_bound: float,
    q_b: float = 0.95,
    alpha: float = 0.05,
    weights: Sequence[float] | None = None,
    n_samples: int | None = None,
    delta_sigma_sample: np.ndarray | None = None,
) -> Result[WeylStoufferOut]:
    """Weyl operator-norm sensitivity interval for correlated Stouffer (prop:weyl).

    Given ||Sigma_hat - Sigma||_op <= b with probability >= q_b, the variance satisfies:
        w^T Sigma_hat w - b ||w||_2^2 <= w^T Sigma w <= w^T Sigma_hat w + b ||w||_2^2.
    Unconditional Type I size bound is min(1, alpha + (1 - q_b)).
    """
    if sigma_op_bound < 0.0 or not math.isfinite(sigma_op_bound):
        raise ValueError("sigma_op_bound must be finite and >= 0.")
    if not (0.0 < q_b <= 1.0):
        raise ValueError("q_b must lie in (0, 1].")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1).")

    z = np.asarray(z_scores, dtype=float)
    m = z.size
    w = np.ones(m, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    psd_res = nearest_correlation_higham(sigma_hat)
    S = psd_res.value.matrix
    flags: list[Flag] = list(psd_res.flags)

    if n_samples is not None:
        h_stab = hellinger_covariance_stability(n_samples, m)
        if h_stab > 0.5:
            flags.append(Flag(FlagCode.HELLINGER_INSTABILITY, {"sqrt_p_over_n": h_stab}))

    hs_gap: float | None = None
    if delta_sigma_sample is not None:
        hs_gap = hs_op_gap_diagnostic(delta_sigma_sample)
        if hs_gap > math.sqrt(m) * 0.75:
            flags.append(Flag(FlagCode.HS_OP_GAP_WARNING, {"gamma_hs_op": hs_gap}))

    num = float(np.dot(w, z))
    var_hat = float(w @ S @ w)
    w_norm2 = float(np.dot(w, w))
    var_lo = var_hat - sigma_op_bound * w_norm2
    var_hi = var_hat + sigma_op_bound * w_norm2
    uncond_size = min(1.0, alpha + (1.0 - q_b))
    entry = weyl_stouffer_interval.__enter_claim__  # type: ignore[attr-defined]

    if var_lo <= 1e-12:
        pvs = [PValue.from_z(float(zi), two_sided=True) for zi in z]
        ac = acat(pvs, weights=w)
        flags.append(
            Flag(
                FlagCode.ACAT_FALLBACK,
                {"var_hat": var_hat, "var_lo": var_lo, "sigma_op_bound": sigma_op_bound},
            )
        )
        return Result(
            value=WeylStoufferOut(
                z_point=None,
                z_interval=None,
                p_point=ac.value.pvalue,
                p_interval=(ac.value.pvalue, ac.value.pvalue),
                directional=False,
                sigma_op_bound=sigma_op_bound,
                bound_confidence_qb=q_b,
                alpha=alpha,
                unconditional_size_bound=uncond_size,
                hs_op_gap_ratio=hs_gap,
            ),
            flags=tuple(flags),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.combine.stouffer.weyl_stouffer_interval",
                params={"sigma_op_bound": sigma_op_bound, "q_b": q_b, "alpha": alpha, "fallback": "acat"},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/stouffer@1",
        )

    z_pt = num / math.sqrt(var_hat)
    z_a = num / math.sqrt(var_hi)
    z_b = num / math.sqrt(var_lo)
    z_min, z_max = (min(z_a, z_b), max(z_a, z_b))
    p_pt = PValue.from_z(z_pt, two_sided=True)
    # Larger |z| -> smaller p-value
    p_lo = PValue.from_z(max(abs(z_min), abs(z_max)), two_sided=True)
    p_hi = PValue.from_z(min(abs(z_min), abs(z_max)), two_sided=True)
    return Result(
        value=WeylStoufferOut(
            z_point=z_pt,
            z_interval=(z_min, z_max),
            p_point=p_pt,
            p_interval=(p_lo, p_hi),
            directional=True,
            sigma_op_bound=sigma_op_bound,
            bound_confidence_qb=q_b,
            alpha=alpha,
            unconditional_size_bound=uncond_size,
            hs_op_gap_ratio=hs_gap,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.stouffer.weyl_stouffer_interval",
            params={"sigma_op_bound": sigma_op_bound, "q_b": q_b, "alpha": alpha},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/stouffer@1",
    )


@dataclass(frozen=True, slots=True)
class FiniteSampleOpBoundOut:
    op_bound: float
    dim_p: int
    n_samples: int
    delta: float
    subgaussian_c: float
    effective_rank: float


@claim("COMBINE.FINITE_SAMPLE_OP_BOUND")
def finite_sample_op_bound(
    dim_p: int,
    n_samples: int,
    *,
    delta: float = 0.05,
    subgaussian_c: float = 1.0,
    effective_rank: float | None = None,
    op_norm_sigma: float = 1.0,
) -> Result[FiniteSampleOpBoundOut]:
    """Oai069/211/265 finite-sample matrix-concentration operator-norm bound for ||Sigma_hat - Sigma||_op.

    Uses the Koltchinskii-Lounici / Vershynin effective-rank concentration envelope:
        b = subgaussian_c * (sqrt((r_eff + log(2 / delta)) / n) + (r_eff + log(2 / delta)) / n).
    """
    if dim_p < 1 or n_samples < 2:
        raise ValueError("Require dim_p >= 1 and n_samples >= 2.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")
    if subgaussian_c <= 0.0 or not math.isfinite(subgaussian_c):
        raise ValueError("subgaussian_c must be finite and > 0.")
    r_eff = float(dim_p) if effective_rank is None else float(effective_rank)
    if r_eff <= 0.0 or r_eff > float(dim_p):
        raise ValueError("effective_rank must lie in (0, dim_p].")

    u = (r_eff + math.log(2.0 / delta)) / float(n_samples)
    if op_norm_sigma <= 0.0 or not math.isfinite(op_norm_sigma):
        raise ValueError('op_norm_sigma must be finite and > 0.')
    bound = float(op_norm_sigma * subgaussian_c * (math.sqrt(u) + u))
    flags: list[Flag] = []
    if bound >= 1.0:
        flags.append(Flag(FlagCode.HELLINGER_INSTABILITY, {"op_bound": bound, "dim_p": dim_p, "n_samples": n_samples}))

    entry = finite_sample_op_bound.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=FiniteSampleOpBoundOut(
            op_bound=bound,
            dim_p=dim_p,
            n_samples=n_samples,
            delta=delta,
            subgaussian_c=subgaussian_c,
            effective_rank=r_eff,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.stouffer.finite_sample_op_bound",
            params={"dim_p": dim_p, "n_samples": n_samples, "delta": delta, "effective_rank": r_eff},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/finite_sample_op_bound@1",
    )

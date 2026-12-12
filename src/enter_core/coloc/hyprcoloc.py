"""Multi-trait Bayesian colocalization (HyPrColoc) — Layer 2.

Promoted from Study 086SvBp2 v4.0 and 086SvCp2 v5.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason


@dataclass(frozen=True)
class HyPrColocOut:
    """Result of K-trait Bayesian single-causal-variant colocalization."""

    n_traits: int
    n_snps: int
    traits: tuple[str, ...]
    pp_coloc: Lifted[float]
    pp_regional: Lifted[float]
    candidate_snp: str | None
    candidate_pp: Lifted[float]
    bar_increment: int = BAR_INCREMENT


def _logsumexp_1d(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -math.inf
    m = float(np.max(arr))
    if not math.isfinite(m):
        return -math.inf
    return m + float(math.log(float(np.sum(np.exp(arr - m)))))


def _wakefield_log_abf(beta: np.ndarray, se: np.ndarray, prior_var: float) -> np.ndarray:
    v = np.square(se)
    r = prior_var / (prior_var + v)
    z = beta / se
    return 0.5 * (np.log(1.0 - r) + r * np.square(z))


@claim("COLOC.HYPRCOLOC")
def compute_hyprcoloc(
    betas: np.ndarray,
    ses: np.ndarray,
    snps: Sequence[str],
    trait_names: Sequence[str],
    *,
    prior_var: float = 0.04,
    p_shared: float = 1e-4,
    p_single: float = 1e-4,
) -> HyPrColocOut:
    """Compute multi-trait HyPrColoc posterior probability across K >= 2 traits.

    Returns strict ``Lifted.missing`` when inputs are degenerate (K < 2, < 2 valid SNPs,
    or non-positive SEs) without coercing missing entries to zero.
    """
    b_arr = np.asarray(betas, dtype=np.float64)
    s_arr = np.asarray(ses, dtype=np.float64)
    traits_t = tuple(str(t) for t in trait_names)

    if b_arr.ndim != 2 or s_arr.ndim != 2 or b_arr.shape != s_arr.shape:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return HyPrColocOut(0, 0, traits_t, miss, miss, None, miss)

    k_traits, n_snps = b_arr.shape
    if k_traits < 2 or len(snps) != n_snps or len(traits_t) != k_traits:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, n_snps, traits_t, miss, miss, None, miss)

    valid_mask = np.all(np.isfinite(b_arr), axis=0) & np.all(np.isfinite(s_arr) & (s_arr > 0.0), axis=0)
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size < 2:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, int(valid_idx.size), traits_t, miss, miss, None, miss)

    b_ok = b_arr[:, valid_idx]
    s_ok = s_arr[:, valid_idx]
    snps_ok = [str(snps[int(i)]) for i in valid_idx]

    log_abfs = np.vstack([_wakefield_log_abf(b_ok[i], s_ok[i], prior_var) for i in range(k_traits)])
    joint_log_abf = np.sum(log_abfs, axis=0)

    log_h_shared = math.log(p_shared) + _logsumexp_1d(joint_log_abf)
    log_h_null = 0.0
    log_h_indep = float(np.sum([math.log(p_single) + _logsumexp_1d(log_abfs[i]) for i in range(k_traits)]))

    denom = _logsumexp_1d(np.array([log_h_null, log_h_shared, log_h_indep], dtype=np.float64))
    pp_coloc_val = float(math.exp(log_h_shared - denom))
    pp_reg_val = float(math.exp(_logsumexp_1d(np.array([log_h_shared, log_h_indep], dtype=np.float64)) - denom))

    snp_post = np.exp(joint_log_abf - _logsumexp_1d(joint_log_abf))
    top_i = int(np.argmax(snp_post))

    return HyPrColocOut(
        n_traits=k_traits,
        n_snps=len(snps_ok),
        traits=traits_t,
        pp_coloc=Lifted.of(round(pp_coloc_val, 6)),
        pp_regional=Lifted.of(round(pp_reg_val, 6)),
        candidate_snp=snps_ok[top_i],
        candidate_pp=Lifted.of(round(float(snp_post[top_i]), 6)),
        bar_increment=BAR_INCREMENT,
    )

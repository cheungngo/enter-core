"""Multi-trait Bayesian colocalization (HyPrColoc) — Layer 2.

Promoted from Study 086SvBp2 v4.0 and 086SvCp2 v5.0 (package provenance only).
v0.5.0: Exact 2^K subset-lattice denominator (Enter-Coupled-Block-Split-A)
eliminating pure-null single-trait false positives.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Flag, Lifted, MissingReason, Provenance, Result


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
    pp_single_trait_max: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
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
    p_shared: float | None = None,
    p_single: float = 1e-4,
    p_conditional: float = 0.02,
) -> HyPrColocOut:
    """Compute multi-trait HyPrColoc posterior probability across K >= 2 traits.

    Uses the exact 2^K subset-lattice denominator (H0, all strict subsets S with
    1 <= |S| < K, H_indep, and H_shared) for K <= 12, preventing a single strong
    trait paired with pure-null traits from inflating pp_coloc. Returns strict
    ``Lifted.missing`` when inputs are degenerate (K < 2, < 2 valid SNPs, or
    non-positive SEs) without coercing missing entries to zero.
    """
    b_arr = np.asarray(betas, dtype=np.float64)
    s_arr = np.asarray(ses, dtype=np.float64)
    traits_t = tuple(str(t) for t in trait_names)

    if b_arr.ndim != 2 or s_arr.ndim != 2 or b_arr.shape != s_arr.shape:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return HyPrColocOut(0, 0, traits_t, miss, miss, None, miss, miss)

    k_traits, n_snps = b_arr.shape
    if k_traits < 2 or len(snps) != n_snps or len(traits_t) != k_traits:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, n_snps, traits_t, miss, miss, None, miss, miss)

    valid_mask = np.all(np.isfinite(b_arr), axis=0) & np.all(np.isfinite(s_arr) & (s_arr > 0.0), axis=0)
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size < 2:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, int(valid_idx.size), traits_t, miss, miss, None, miss, miss)

    b_ok = b_arr[:, valid_idx]
    s_ok = s_arr[:, valid_idx]
    snps_ok = [str(snps[int(i)]) for i in valid_idx]

    log_abfs = np.vstack([_wakefield_log_abf(b_ok[i], s_ok[i], prior_var) for i in range(k_traits)])
    joint_log_abf = np.sum(log_abfs, axis=0)

    # Foley et al. (2021) HyPrColoc conditional prior scaling: p(S) = p_single * p_c^(|S|-1)
    log_p1 = math.log(p_single)
    log_pc = math.log(p_conditional)
    if p_shared is not None:
        log_p_all = math.log(p_shared)
    else:
        log_p_all = log_p1 + (k_traits - 1) * log_pc

    log_h_null = 0.0
    log_h_shared = log_p_all + _logsumexp_1d(joint_log_abf)

    # Independent causal SNPs across all K traits
    per_trait_lse = np.array([_logsumexp_1d(log_abfs[i]) for i in range(k_traits)], dtype=np.float64)
    if k_traits == 2:
        # Exact H3: i != j pairs only
        m_cnt = len(snps_ok)
        h3_terms = [
            float(log_abfs[0, i] + log_abfs[1, j])
            for i in range(m_cnt)
            for j in range(m_cnt)
            if i != j
        ]
        log_h_indep = 2.0 * log_p1 + _logsumexp_1d(np.asarray(h3_terms, dtype=np.float64))
    else:
        log_h_indep = float(np.sum(log_p1 + per_trait_lse))

    # Strict subset hypotheses 1 <= |S| < K (fixes single-trait false-positive bug)
    subset_logs: list[float] = []
    single_trait_logs: list[float] = []
    if k_traits <= 12:
        for size in range(1, k_traits):
            prior_s = log_p1 + (size - 1) * log_pc
            for comb in itertools.combinations(range(k_traits), size):
                if size == 1:
                    val = prior_s + float(per_trait_lse[comb[0]])
                    single_trait_logs.append(val)
                    subset_logs.append(val)
                else:
                    sub_sum = np.sum(log_abfs[list(comb), :], axis=0)
                    subset_logs.append(prior_s + _logsumexp_1d(sub_sum))
    else:
        # Large-K fallback: always include all single-trait hypotheses and top leave-one-out subsets
        for i in range(k_traits):
            val = log_p1 + float(per_trait_lse[i])
            single_trait_logs.append(val)
            subset_logs.append(val)
        prior_loo = log_p1 + (k_traits - 2) * log_pc
        for i in range(k_traits):
            loo_sum = joint_log_abf - log_abfs[i]
            subset_logs.append(prior_loo + _logsumexp_1d(loo_sum))

    all_hyp_logs = np.asarray([log_h_null, log_h_shared, log_h_indep, *subset_logs], dtype=np.float64)
    denom = _logsumexp_1d(all_hyp_logs)

    pp_coloc_val = float(math.exp(log_h_shared - denom))
    pp_reg_val = float(math.exp(_logsumexp_1d(np.array([log_h_shared, log_h_indep], dtype=np.float64)) - denom))
    pp_single_max = float(math.exp(max(single_trait_logs) - denom)) if single_trait_logs else 0.0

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
        pp_single_trait_max=Lifted.of(round(pp_single_max, 6)),
        bar_increment=BAR_INCREMENT,
    )


def compute_hyprcoloc_result(
    betas: np.ndarray,
    ses: np.ndarray,
    snps: Sequence[str],
    trait_names: Sequence[str],
    *,
    prior_var: float = 0.04,
    p_shared: float | None = None,
    p_single: float = 1e-4,
    p_conditional: float = 0.02,
) -> Result[HyPrColocOut]:
    """Result[T]-enveloped wrapper around ``compute_hyprcoloc`` (ADR-004)."""
    out = compute_hyprcoloc(
        betas,
        ses,
        snps,
        trait_names,
        prior_var=prior_var,
        p_shared=p_shared,
        p_single=p_single,
        p_conditional=p_conditional,
    )
    flags: list[Flag] = []
    if out.pp_coloc.is_missing:
        flags.append(Flag(code="HYPRCOLOC_MISSING", detail="Inputs insufficient or degenerate for HyPrColoc."))
    return Result(
        schema="enter_core.coloc.hyprcoloc.v1",
        value=out,
        provenance=Provenance(
            function="enter_core.coloc.hyprcoloc.compute_hyprcoloc",
            claim_id="COLOC.HYPRCOLOC",
        ),
        flags=tuple(flags),
    )


@dataclass(frozen=True)
class StratifiedHyPrColocOut:
    """Joint multi-trait HyPrColoc paired with anchor-trait pairwise PP.H4 stratification."""

    anchor_trait: str
    joint_pp: float
    pairwise_pph4: dict[str, float]
    max_anchor_pairwise_pph4: float
    best_secondary_trait: str | None
    joint_pass: bool
    pairwise_anchor_pass: bool
    tier: str
    min_coloc_pph4: float
    n_snps: int


def compute_pairwise_coloc_pph4(
    beta1: np.ndarray,
    se1: np.ndarray,
    beta2: np.ndarray,
    se2: np.ndarray,
    *,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
    prior_var: float = 0.04,
) -> float:
    """Compute Wakefield ABF pairwise colocalization posterior PP.H4 for two traits."""
    b1 = np.asarray(beta1, dtype=np.float64)
    s1 = np.asarray(se1, dtype=np.float64)
    b2 = np.asarray(beta2, dtype=np.float64)
    s2 = np.asarray(se2, dtype=np.float64)
    mask = np.isfinite(b1) & np.isfinite(s1) & (s1 > 0.0) & np.isfinite(b2) & np.isfinite(s2) & (s2 > 0.0)
    if int(np.sum(mask)) < 2:
        return float("nan")
    labf1 = _wakefield_log_abf(b1[mask], s1[mask], prior_var)
    labf2 = _wakefield_log_abf(b2[mask], s2[mask], prior_var)
    l0 = 0.0
    l1 = math.log(p1) + _logsumexp_1d(labf1)
    l2 = math.log(p2) + _logsumexp_1d(labf2)
    # H3: distinct causal variants (i != j)
    l12_all = _logsumexp_1d(labf1) + _logsumexp_1d(labf2)
    l_same = _logsumexp_1d(labf1 + labf2)
    if l12_all > l_same + 1e-12:
        l3 = math.log(p1) + math.log(p2) + l12_all + math.log1p(-math.exp(l_same - l12_all))
    else:
        l3 = -math.inf
    l4 = math.log(p12) + l_same
    denom = _logsumexp_1d(np.array([l0, l1, l2, l3, l4], dtype=np.float64))
    return float(math.exp(l4 - denom))


def stratify_hyprcoloc_tier(
    betas_by_trait: Mapping[str, np.ndarray],
    ses_by_trait: Mapping[str, np.ndarray],
    *,
    anchor_trait: str,
    min_coloc_pph4: float = 0.80,
    prior_var: float = 0.04,
) -> StratifiedHyPrColocOut:
    """Stratify joint multi-trait HyPrColoc against anchor-disease pairwise PP.H4.

    Prevents secondary-trait-only colocalization (e.g. LDL/HDL/TG colocalizing while
    the anchor disease trait is null) from silently passing H2 certification:
      - ``H2_CERTIFIED_ANCHOR_TRAIT``: joint_pass AND pairwise_anchor_pass
      - ``H2_SECONDARY_ONLY_NON_ANCHOR``: joint_pass AND NOT pairwise_anchor_pass
      - ``H1_SUGGESTIVE``: otherwise
    """
    if anchor_trait not in betas_by_trait or anchor_trait not in ses_by_trait:
        raise ValueError(f"anchor_trait {anchor_trait!r} missing from betas_by_trait/ses_by_trait")
    trait_names = list(betas_by_trait.keys())
    beta_mat = np.vstack([np.asarray(betas_by_trait[t], dtype=np.float64) for t in trait_names])
    se_mat = np.vstack([np.asarray(ses_by_trait[t], dtype=np.float64) for t in trait_names])
    snps = [f'snp_{i}' for i in range(int(beta_mat.shape[1]))]
    joint_out = compute_hyprcoloc(beta_mat, se_mat, snps=snps, trait_names=trait_names, prior_var=prior_var)
    joint_pp = float('nan') if (isinstance(joint_out.pp_coloc, Lifted) and joint_out.pp_coloc.is_missing) else float(joint_out.pp_coloc.unwrap() if isinstance(joint_out.pp_coloc, Lifted) else joint_out.pp_coloc)

    b_anchor = np.asarray(betas_by_trait[anchor_trait], dtype=np.float64)
    s_anchor = np.asarray(ses_by_trait[anchor_trait], dtype=np.float64)
    pairwise: dict[str, float] = {}
    best_trait: str | None = None
    best_val = float("-inf")
    for t in trait_names:
        if t == anchor_trait:
            continue
        pph4 = compute_pairwise_coloc_pph4(
            b_anchor,
            s_anchor,
            np.asarray(betas_by_trait[t], dtype=np.float64),
            np.asarray(ses_by_trait[t], dtype=np.float64),
            prior_var=prior_var,
        )
        pairwise[t] = pph4
        if math.isfinite(pph4) and pph4 > best_val:
            best_val = pph4
            best_trait = t

    max_pw = best_val if math.isfinite(best_val) else float("nan")
    joint_pass = math.isfinite(joint_pp) and joint_pp >= min_coloc_pph4
    pairwise_pass = math.isfinite(max_pw) and max_pw >= min_coloc_pph4

    if joint_pass and pairwise_pass:
        tier = "H2_CERTIFIED_ANCHOR_TRAIT"
    elif joint_pass and not pairwise_pass:
        tier = "H2_SECONDARY_ONLY_NON_ANCHOR"
    else:
        tier = "H1_SUGGESTIVE"

    return StratifiedHyPrColocOut(
        anchor_trait=anchor_trait,
        joint_pp=joint_pp,
        pairwise_pph4=pairwise,
        max_anchor_pairwise_pph4=max_pw,
        best_secondary_trait=best_trait,
        joint_pass=joint_pass,
        pairwise_anchor_pass=pairwise_pass,
        tier=tier,
        min_coloc_pph4=min_coloc_pph4,
        n_snps=int(beta_mat.shape[1]),
    )

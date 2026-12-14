"""Multi-trait Bayesian colocalization (HyPrColoc) — Layer 2.

Implements EC-001 through EC-008, EC-013 through EC-025, EC-028, ADR-012, and ADR-013:
- Exact 2^K subset-lattice denominator (K <= 12) with explicit reduced-mode disclosure (K > 12).
- Linear-complexity O(M) two-trait H3 computation via stable logdiffexp.
- Canonical ColocalizationPrior with domain validation and matched-prior two-trait parity.
- Typed FlagCode.HYPRCOLOC_MISSING / HYPRCOLOC_APPROXIMATE with structured detail mappings.
- Full float64 precision (zero internal rounding) and fail-closed UNDETERMINED stratification.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.numerics.logspace import logdiffexp
from enter_core.types import BAR_INCREMENT, Flag, FlagCode, Lifted, MissingReason, Provenance, Result


class ColocComputationMode(str, Enum):
    """Declared hypothesis-space evaluation mode for multi-trait colocalization (EC-003, EC-018)."""

    EXACT_DECLARED_MODEL = "exact_declared_model"
    REDUCED_SUBSET_MODEL = "reduced_subset_model"
    REFERENCE_ENUMERATION = "reference_enumeration"
    APPROXIMATE = "approximate"


@dataclass(frozen=True, slots=True)
class ColocalizationPrior:
    """Canonical validated prior specification unifying joint and pairwise colocalization (EC-006, EC-015)."""

    model_id: str = "wakefield_single_causal_v1"
    trait_prior: float = 1e-4
    shared_prior: float | None = None
    conditional_prior: float | None = 0.02
    effect_prior_variance: float = 0.04
    normalization_policy: str = "unnormalized_bayes_factors"

    def __post_init__(self) -> None:
        if not math.isfinite(self.effect_prior_variance) or self.effect_prior_variance <= 0.0:
            raise ValueError(f"effect_prior_variance must be finite and > 0, got {self.effect_prior_variance!r}")
        if not math.isfinite(self.trait_prior) or not (0.0 < self.trait_prior < 1.0):
            raise ValueError(f"trait_prior must lie in (0, 1), got {self.trait_prior!r}")
        if self.shared_prior is not None:
            if not math.isfinite(self.shared_prior) or not (0.0 < self.shared_prior < 1.0):
                raise ValueError(f"shared_prior must lie in (0, 1), got {self.shared_prior!r}")
            if self.shared_prior > self.trait_prior:
                raise ValueError(f"shared_prior ({self.shared_prior!r}) cannot exceed trait_prior ({self.trait_prior!r})")
        if self.conditional_prior is not None and (
            not math.isfinite(self.conditional_prior) or not (0.0 < self.conditional_prior < 1.0)
        ):
            raise ValueError(f"conditional_prior must lie in (0, 1), got {self.conditional_prior!r}")
        if self.shared_prior is None and self.conditional_prior is None:
            raise ValueError("Either shared_prior or conditional_prior must be specified.")

    def log_shared_prior(self, k_traits: int) -> float:
        if self.shared_prior is not None:
            return math.log(self.shared_prior)
        assert self.conditional_prior is not None
        return math.log(self.trait_prior) + (k_traits - 1) * math.log(self.conditional_prior)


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
    computation_mode: ColocComputationMode = ColocComputationMode.EXACT_DECLARED_MODEL
    n_possible_trait_subsets: int = 0
    n_evaluated_trait_subsets: int = 0
    n_omitted_trait_subsets: int = 0
    approximation_used: bool = False
    retained_snps: tuple[str, ...] = ()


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


def _two_trait_h3_log_sum_reference(labf1: np.ndarray, labf2: np.ndarray) -> float:
    """Explicit O(M^2) reference sum over all i != j pairs (used for small-fixture validation)."""
    m_cnt = labf1.size
    h3_terms = [
        float(labf1[i] + labf2[j])
        for i in range(m_cnt)
        for j in range(m_cnt)
        if i != j
    ]
    return _logsumexp_1d(np.asarray(h3_terms, dtype=np.float64))


def _two_trait_h3_log_sum_linear(labf1: np.ndarray, labf2: np.ndarray) -> float:
    """Exact O(M) distinct-variant sum: log(sum_{i!=j} a_i b_j) = logdiffexp(log(sum a) + log(sum b), log(sum a_i b_i))."""
    l12_all = _logsumexp_1d(labf1) + _logsumexp_1d(labf2)
    l_same = _logsumexp_1d(labf1 + labf2)
    return logdiffexp(l12_all, l_same)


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
    prior: ColocalizationPrior | None = None,
    allow_reduced_subsets: bool = True,
) -> HyPrColocOut:
    """Compute multi-trait HyPrColoc posterior probability across K >= 2 traits at full float64 precision.

    Uses the exact 2^K subset-lattice denominator (H0, all strict subsets S with
    1 <= |S| < K, H_indep, and H_shared) for K <= 12. For K > 12, switches to the
    explicitly declared REDUCED_SUBSET_MODEL (singletons + leave-one-out subsets)
    when ``allow_reduced_subsets=True`` or returns ``Lifted.missing(METHOD_UNAVAILABLE)``.
    Two-trait H3 uses the exact O(M) algebraic identity via ``logdiffexp``.
    """
    b_arr = np.asarray(betas, dtype=np.float64)
    s_arr = np.asarray(ses, dtype=np.float64)
    traits_t = tuple(str(t) for t in trait_names)

    if prior is not None:
        eff_prior = prior
    else:
        try:
            eff_prior = ColocalizationPrior(
                trait_prior=p_single,
                shared_prior=p_shared,
                conditional_prior=p_conditional,
                effect_prior_variance=prior_var,
            )
        except ValueError:
            miss = Lifted.missing(MissingReason.INVALID_INPUT)
            return HyPrColocOut(len(traits_t), 0, traits_t, miss, miss, None, miss, miss)

    if b_arr.ndim != 2 or s_arr.ndim != 2 or b_arr.shape != s_arr.shape:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return HyPrColocOut(0, 0, traits_t, miss, miss, None, miss, miss)

    k_traits, n_snps = b_arr.shape
    if k_traits < 2 or len(snps) != n_snps or len(traits_t) != k_traits:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, n_snps, traits_t, miss, miss, None, miss, miss)

    if len(set(traits_t)) != len(traits_t) or len(set(str(s) for s in snps)) != len(snps):
        miss = Lifted.missing(MissingReason.INVALID_INPUT)
        return HyPrColocOut(k_traits, n_snps, traits_t, miss, miss, None, miss, miss)

    valid_mask = np.all(np.isfinite(b_arr), axis=0) & np.all(np.isfinite(s_arr) & (s_arr > 0.0), axis=0)
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size < 2:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return HyPrColocOut(k_traits, int(valid_idx.size), traits_t, miss, miss, None, miss, miss)

    if k_traits > 12 and not allow_reduced_subsets:
        miss = Lifted.missing(MissingReason.METHOD_UNAVAILABLE)
        return HyPrColocOut(
            k_traits,
            int(valid_idx.size),
            traits_t,
            miss,
            miss,
            None,
            miss,
            miss,
            computation_mode=ColocComputationMode.REDUCED_SUBSET_MODEL,
            n_possible_trait_subsets=(1 << k_traits) - 2,
            n_evaluated_trait_subsets=0,
            n_omitted_trait_subsets=(1 << k_traits) - 2,
            approximation_used=True,
        )

    b_ok = b_arr[:, valid_idx]
    s_ok = s_arr[:, valid_idx]
    snps_ok = tuple(str(snps[int(i)]) for i in valid_idx)

    log_abfs = np.vstack([_wakefield_log_abf(b_ok[i], s_ok[i], eff_prior.effect_prior_variance) for i in range(k_traits)])
    joint_log_abf = np.sum(log_abfs, axis=0)

    log_p1 = math.log(eff_prior.trait_prior)
    log_pc = math.log(eff_prior.conditional_prior if eff_prior.conditional_prior is not None else 0.02)
    log_p_all = eff_prior.log_shared_prior(k_traits)

    log_h_null = 0.0
    log_h_shared = log_p_all + _logsumexp_1d(joint_log_abf)

    per_trait_lse = np.array([_logsumexp_1d(log_abfs[i]) for i in range(k_traits)], dtype=np.float64)
    if k_traits == 2:
        log_h_indep = 2.0 * log_p1 + _two_trait_h3_log_sum_linear(log_abfs[0], log_abfs[1])
    else:
        log_h_indep = float(np.sum(log_p1 + per_trait_lse))

    n_possible_subsets = (1 << k_traits) - 2
    subset_logs: list[float] = []
    single_trait_logs: list[float] = []
    if k_traits <= 12:
        mode = ColocComputationMode.EXACT_DECLARED_MODEL
        approx_used = False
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
        mode = ColocComputationMode.REDUCED_SUBSET_MODEL
        approx_used = True
        for i in range(k_traits):
            val = log_p1 + float(per_trait_lse[i])
            single_trait_logs.append(val)
            subset_logs.append(val)
        prior_loo = log_p1 + (k_traits - 2) * log_pc
        for i in range(k_traits):
            loo_sum = joint_log_abf - log_abfs[i]
            subset_logs.append(prior_loo + _logsumexp_1d(loo_sum))

    n_eval_subsets = len(subset_logs)
    n_omitted = max(0, n_possible_subsets - n_eval_subsets)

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
        pp_coloc=Lifted.of(pp_coloc_val),
        pp_regional=Lifted.of(pp_reg_val),
        candidate_snp=snps_ok[top_i],
        candidate_pp=Lifted.of(float(snp_post[top_i])),
        pp_single_trait_max=Lifted.of(pp_single_max),
        bar_increment=BAR_INCREMENT,
        computation_mode=mode,
        n_possible_trait_subsets=n_possible_subsets,
        n_evaluated_trait_subsets=n_eval_subsets,
        n_omitted_trait_subsets=n_omitted,
        approximation_used=approx_used,
        retained_snps=snps_ok,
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
    prior: ColocalizationPrior | None = None,
    allow_reduced_subsets: bool = True,
) -> Result[HyPrColocOut]:
    """Result[T]-enveloped wrapper around ``compute_hyprcoloc`` using typed FlagCodes (EC-001, EC-002)."""
    out = compute_hyprcoloc(
        betas,
        ses,
        snps,
        trait_names,
        prior_var=prior_var,
        p_shared=p_shared,
        p_single=p_single,
        p_conditional=p_conditional,
        prior=prior,
        allow_reduced_subsets=allow_reduced_subsets,
    )
    flags: list[Flag] = []
    if out.pp_coloc.is_missing:
        flags.append(
            Flag(
                code=FlagCode.HYPRCOLOC_MISSING,
                detail={
                    "method": "compute_hyprcoloc",
                    "n_traits": out.n_traits,
                    "n_variants": out.n_snps,
                    "reasons": sorted(r.value for r in out.pp_coloc.reasons),
                },
            )
        )
    if out.approximation_used:
        flags.append(
            Flag(
                code=FlagCode.HYPRCOLOC_APPROXIMATE,
                detail={
                    "mode": out.computation_mode.value,
                    "n_traits": out.n_traits,
                    "n_possible_trait_subsets": out.n_possible_trait_subsets,
                    "n_evaluated_trait_subsets": out.n_evaluated_trait_subsets,
                    "n_omitted_trait_subsets": out.n_omitted_trait_subsets,
                },
            )
        )
    return Result(
        schema="enter_core.coloc.hyprcoloc.v2",
        value=out,
        provenance=Provenance(
            function="enter_core.coloc.hyprcoloc.compute_hyprcoloc",
            claim_id="COLOC.HYPRCOLOC",
            params={
                "prior_var": prior.effect_prior_variance if prior is not None else prior_var,
                "p_single": prior.trait_prior if prior is not None else p_single,
                "p_shared": prior.shared_prior if prior is not None else p_shared,
                "p_conditional": prior.conditional_prior if prior is not None else p_conditional,
                "computation_mode": out.computation_mode.value,
            },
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
    joint_pp_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    max_anchor_pairwise_pph4_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    n_secondary_traits: int = 0
    n_valid_pairwise_comparisons: int = 0
    n_missing_pairwise_comparisons: int = 0


def compute_pairwise_coloc_lifted(
    beta1: np.ndarray,
    se1: np.ndarray,
    beta2: np.ndarray,
    se2: np.ndarray,
    *,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
    prior_var: float = 0.04,
) -> Lifted[float]:
    """Compute Wakefield ABF pairwise colocalization posterior PP.H4 as Lifted[float] (EC-007)."""
    if not (
        math.isfinite(prior_var)
        and prior_var > 0.0
        and math.isfinite(p1)
        and 0.0 < p1 < 1.0
        and math.isfinite(p2)
        and 0.0 < p2 < 1.0
        and math.isfinite(p12)
        and 0.0 < p12 < 1.0
    ):
        return Lifted.missing(MissingReason.INVALID_INPUT)

    b1 = np.asarray(beta1, dtype=np.float64)
    s1 = np.asarray(se1, dtype=np.float64)
    b2 = np.asarray(beta2, dtype=np.float64)
    s2 = np.asarray(se2, dtype=np.float64)
    if b1.shape != s1.shape or b2.shape != s2.shape or b1.shape != b2.shape or b1.ndim != 1:
        return Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
    mask = np.isfinite(b1) & np.isfinite(s1) & (s1 > 0.0) & np.isfinite(b2) & np.isfinite(s2) & (s2 > 0.0)
    if int(np.sum(mask)) < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    labf1 = _wakefield_log_abf(b1[mask], s1[mask], prior_var)
    labf2 = _wakefield_log_abf(b2[mask], s2[mask], prior_var)
    l0 = 0.0
    l1 = math.log(p1) + _logsumexp_1d(labf1)
    l2 = math.log(p2) + _logsumexp_1d(labf2)
    l3 = math.log(p1) + math.log(p2) + _two_trait_h3_log_sum_linear(labf1, labf2)
    l4 = math.log(p12) + _logsumexp_1d(labf1 + labf2)
    denom = _logsumexp_1d(np.array([l0, l1, l2, l3, l4], dtype=np.float64))
    return Lifted.of(float(math.exp(l4 - denom)))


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
    """Compute Wakefield ABF pairwise colocalization posterior PP.H4 (float compatibility wrapper)."""
    res = compute_pairwise_coloc_lifted(
        beta1, se1, beta2, se2, p1=p1, p2=p2, p12=p12, prior_var=prior_var
    )
    return float("nan") if res.is_missing else float(res.unwrap())


def stratify_hyprcoloc_tier(
    betas_by_trait: Mapping[str, np.ndarray],
    ses_by_trait: Mapping[str, np.ndarray],
    *,
    anchor_trait: str,
    min_coloc_pph4: float = 0.80,
    prior_var: float = 0.04,
    p_single: float = 1e-4,
    p_conditional: float = 0.02,
    p12: float | None = None,
) -> StratifiedHyPrColocOut:
    """Stratify joint multi-trait HyPrColoc against anchor-disease pairwise PP.H4 (EC-008, EC-023).

    Fails closed: when joint colocalization is unavailable/missing, assigns
    ``UNDETERMINED`` rather than ``H1_SUGGESTIVE``.
      - ``H2_CERTIFIED_ANCHOR_TRAIT``: joint_pass AND pairwise_anchor_pass
      - ``H2_SECONDARY_ONLY_NON_ANCHOR``: joint_pass AND NOT pairwise_anchor_pass
      - ``H1_SUGGESTIVE``: joint evaluated and below threshold
      - ``UNDETERMINED``: joint colocalization unavailable / missing
    """
    if anchor_trait not in betas_by_trait or anchor_trait not in ses_by_trait:
        raise ValueError(f"anchor_trait {anchor_trait!r} missing from betas_by_trait/ses_by_trait")
    trait_names = list(betas_by_trait.keys())
    beta_mat = np.vstack([np.asarray(betas_by_trait[t], dtype=np.float64) for t in trait_names])
    se_mat = np.vstack([np.asarray(ses_by_trait[t], dtype=np.float64) for t in trait_names])
    snps = [f"snp_{i}" for i in range(int(beta_mat.shape[1]))]
    joint_out = compute_hyprcoloc(
        beta_mat,
        se_mat,
        snps=snps,
        trait_names=trait_names,
        prior_var=prior_var,
        p_single=p_single,
        p_conditional=p_conditional,
    )
    joint_lifted = joint_out.pp_coloc
    joint_pp = float("nan") if joint_lifted.is_missing else float(joint_lifted.unwrap())

    eff_p12 = p12 if p12 is not None else (p_single * p_conditional)
    b_anchor = np.asarray(betas_by_trait[anchor_trait], dtype=np.float64)
    s_anchor = np.asarray(ses_by_trait[anchor_trait], dtype=np.float64)
    pairwise: dict[str, float] = {}
    best_trait: str | None = None
    best_val = float("-inf")
    n_valid_pw = 0
    n_miss_pw = 0
    secondary = [t for t in trait_names if t != anchor_trait]
    for t in secondary:
        pph4_l = compute_pairwise_coloc_lifted(
            b_anchor,
            s_anchor,
            np.asarray(betas_by_trait[t], dtype=np.float64),
            np.asarray(ses_by_trait[t], dtype=np.float64),
            p1=p_single,
            p2=p_single,
            p12=eff_p12,
            prior_var=prior_var,
        )
        if pph4_l.is_missing:
            pairwise[t] = float("nan")
            n_miss_pw += 1
        else:
            pph4 = float(pph4_l.unwrap())
            pairwise[t] = pph4
            n_valid_pw += 1
            if pph4 > best_val:
                best_val = pph4
                best_trait = t

    max_pw_lifted = Lifted.of(best_val) if n_valid_pw > 0 else Lifted.missing(MissingReason.NOT_EVALUATED)
    max_pw = float(best_val) if n_valid_pw > 0 else float("nan")
    joint_pass = (not joint_lifted.is_missing) and joint_pp >= min_coloc_pph4
    pairwise_pass = (not max_pw_lifted.is_missing) and max_pw >= min_coloc_pph4

    if joint_lifted.is_missing:
        tier = "UNDETERMINED"
    elif joint_pass and pairwise_pass:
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
        joint_pp_lifted=joint_lifted,
        max_anchor_pairwise_pph4_lifted=max_pw_lifted,
        n_secondary_traits=len(secondary),
        n_valid_pairwise_comparisons=n_valid_pw,
        n_missing_pairwise_comparisons=n_miss_pw,
    )

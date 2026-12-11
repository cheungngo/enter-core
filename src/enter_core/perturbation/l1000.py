"""L1000 Huber connectivity reversal with compound primary null & VIF gene-sampling null (ADR-003)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import norm

from enter_core.claims.decorators import claim
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


class L1000SignConvention(str, Enum):
    """ADR-003: CMap connectivity convention where negative score = disease reversal."""

    NEGATIVE_IS_REVERSAL = "NEGATIVE_IS_REVERSAL"


@dataclass(frozen=True, slots=True)
class L1000Out:
    score: Lifted[float]
    sign_convention: L1000SignConvention
    delta: float
    n_aligned: int
    n_signature: int
    coverage: float
    n_landmark: int
    n_inferred: int
    p_compound_null: PValue | None
    p_gene_vif_null: PValue | None
    vif: float | None


def _huber_dot(x: np.ndarray, y: np.ndarray, delta: float) -> float:
    """Bounded Huber inner product: sum(clip(x, -d, d) * clip(y, -d, d)) / n."""
    xc = np.clip(x, -delta, delta)
    yc = np.clip(y, -delta, delta)
    return float(np.mean(xc * yc))


@claim("PERTURBATION.L1000")
def score_l1000_reversal(
    disease_signature: Mapping[str, float],
    compound_profile: Mapping[str, float],
    *,
    background_compounds: Sequence[Mapping[str, float]] | None = None,
    landmark_genes: set[str] | frozenset[str] | None = None,
    delta: float = 2.0,
    min_n_obs: int = 10,
    min_coverage: float = 0.5,
    inter_gene_corr: float = 0.0,
    rng: np.random.Generator | None = None,
    n_gene_perm: int = 200,
) -> Result[L1000Out]:
    """Compute Huber L1000 connectivity score (ADR-003: negative = reversal, default delta = 2.0).

    - Primary null (compound null): score the same disease signature against background compounds
      in the same cell line and dose bin.
    - Secondary null (gene-sampling null): sample non-signature genes without replacement and
      apply the Wu & Smyth (2012) variance inflation factor VIF = 1 + (m - 1) * rho_bar.
    """
    if delta <= 0.0 or not math.isfinite(delta):
        raise ValueError(f"delta must be finite and > 0, got {delta}")
    if not (0.0 <= inter_gene_corr < 1.0):
        raise ValueError(f"inter_gene_corr must lie in [0, 1), got {inter_gene_corr}")

    sig_genes = [g for g, v in disease_signature.items() if math.isfinite(float(v))]
    n_sig = len(sig_genes)
    aligned_genes = [
        g for g in sig_genes if g in compound_profile and math.isfinite(float(compound_profile[g]))
    ]
    n_obs = len(aligned_genes)
    cov = (n_obs / n_sig) if n_sig > 0 else 0.0

    flags: list[Flag] = []
    if landmark_genes is not None:
        n_land = sum(1 for g in aligned_genes if g in landmark_genes)
        n_inf = n_obs - n_land
        if n_inf == 0 and n_land > 0:
            flags.append(Flag(FlagCode.LANDMARK_ONLY, {"n_landmark": n_land}))
        elif n_inf > 0:
            flags.append(Flag(FlagCode.INFERRED_GENES_INCLUDED, {"n_landmark": n_land, "n_inferred": n_inf}))
    else:
        n_land = n_obs
        n_inf = 0

    entry = score_l1000_reversal.__enter_claim__  # type: ignore[attr-defined]
    if n_obs < min_n_obs or cov < min_coverage:
        out = L1000Out(
            score=Lifted.missing(MissingReason.LOW_COVERAGE),
            sign_convention=L1000SignConvention.NEGATIVE_IS_REVERSAL,
            delta=delta,
            n_aligned=n_obs,
            n_signature=n_sig,
            coverage=cov,
            n_landmark=n_land,
            n_inferred=n_inf,
            p_compound_null=None,
            p_gene_vif_null=None,
            vif=None,
        )
        return Result(
            value=out,
            flags=tuple(flags),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.perturbation.l1000.score_l1000_reversal",
                params={"delta": delta, "min_n_obs": min_n_obs, "min_coverage": min_coverage},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/l1000@1",
        )

    x_sig = np.array([float(disease_signature[g]) for g in aligned_genes], dtype=float)
    y_cmp = np.array([float(compound_profile[g]) for g in aligned_genes], dtype=float)
    obs_score = _huber_dot(x_sig, y_cmp, delta)

    # Primary null: compound null (negative = stronger reversal)
    p_comp: PValue | None = None
    if background_compounds:
        bg_scores: list[float] = []
        for bg in background_compounds:
            bg_aligned = [g for g in aligned_genes if g in bg and math.isfinite(float(bg[g]))]
            if len(bg_aligned) >= min_n_obs:
                xb = np.array([float(disease_signature[g]) for g in bg_aligned], dtype=float)
                yb = np.array([float(bg[g]) for g in bg_aligned], dtype=float)
                bg_scores.append(_huber_dot(xb, yb, delta))
        if bg_scores:
            n_le = sum(1 for s in bg_scores if s <= obs_score)
            p_emp = (n_le + 1.0) / (len(bg_scores) + 1.0)
            p_comp = PValue.from_p(p_emp, tail=Tail.LOWER)

    # Secondary null: gene-sampling without replacement excluding signature genes + VIF
    p_gene: PValue | None = None
    vif_val: float | None = None
    lineage: tuple[int, ...] | None = None
    non_sig_pool = [
        float(v)
        for g, v in compound_profile.items()
        if g not in disease_signature and math.isfinite(float(v))
    ]
    if len(non_sig_pool) >= n_obs and rng is not None:
        require_rng(rng)
        lineage = seed_lineage(rng)
        pool_arr = np.asarray(non_sig_pool, dtype=float)
        null_draws = np.empty(n_gene_perm, dtype=float)
        for i in range(n_gene_perm):
            idx = rng.choice(pool_arr.size, size=n_obs, replace=False)
            null_draws[i] = _huber_dot(x_sig, pool_arr[idx], delta)
        mu_null = float(np.mean(null_draws))
        var_null = float(np.var(null_draws, ddof=1))
        vif_val = 1.0 + (n_obs - 1.0) * inter_gene_corr
        sd_vif = math.sqrt(max(var_null * vif_val, 1e-18))
        z_vif = (obs_score - mu_null) / sd_vif
        # Lower tail: negative z = reversal
        p_gene = PValue.from_z(z_vif, two_sided=False, tail=Tail.LOWER)

    out = L1000Out(
        score=Lifted.of(obs_score),
        sign_convention=L1000SignConvention.NEGATIVE_IS_REVERSAL,
        delta=delta,
        n_aligned=n_obs,
        n_signature=n_sig,
        coverage=cov,
        n_landmark=n_land,
        n_inferred=n_inf,
        p_compound_null=p_comp,
        p_gene_vif_null=p_gene,
        vif=vif_val,
    )
    return Result(
        value=out,
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.perturbation.l1000.score_l1000_reversal",
            params={
                "delta": delta,
                "sign_convention": L1000SignConvention.NEGATIVE_IS_REVERSAL.value,
                "min_n_obs": min_n_obs,
                "min_coverage": min_coverage,
                "inter_gene_corr": inter_gene_corr,
            },
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/l1000@1",
    )

"""Calibrated cross-ancestry Jaccard null with block-diagonal LD and Oai122 deletion-trace check."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.ld.blocks import BlockDiagonalLD
from enter_core.numerics.psd import psd_sqrt
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


@dataclass(frozen=True, slots=True)
class DeletionTraceOut:
    n_total: int
    n_valid: int
    coverage: float
    passed: bool


def deletion_trace_overlap_check(
    valid_mask_a: Sequence[bool] | np.ndarray,
    valid_mask_b: Sequence[bool] | np.ndarray,
    *,
    min_coverage: float = 0.50,
) -> DeletionTraceOut:
    """Oai122 deletion-trace overlap recovery check across two ancestry profiles."""
    ma = np.asarray(valid_mask_a, dtype=bool)
    mb = np.asarray(valid_mask_b, dtype=bool)
    if ma.shape != mb.shape or ma.size == 0:
        raise ValueError("valid masks must be non-empty and identically shaped.")
    both = ma & mb
    cov = float(np.mean(both))
    return DeletionTraceOut(
        n_total=int(ma.size),
        n_valid=int(np.sum(both)),
        coverage=cov,
        passed=cov >= min_coverage,
    )


@dataclass(frozen=True, slots=True)
class CrossAncestryJaccardOut:
    observed_jaccard: float
    null_mean_jaccard: float
    pvalue_upper: PValue
    calibrated_sigma2_by_ancestry: dict[str, float]
    sensitivity_grid: dict[str, float]
    top_k: int


def _top_k_jaccard(za: np.ndarray, zb: np.ndarray, k: int) -> float:
    top_a = set(np.argsort(-np.abs(za))[:k].tolist())
    top_b = set(np.argsort(-np.abs(zb))[:k].tolist())
    return len(top_a & top_b) / float(len(top_a | top_b))


@claim("CROSS_ANCESTRY.JACCARD")
def cross_ancestry_jaccard_nulls(
    z_a: np.ndarray,
    z_b: np.ndarray,
    *,
    ld_a: BlockDiagonalLD,
    ld_b: BlockDiagonalLD,
    n_by_ancestry: Mapping[str, int],
    ancestry_names: tuple[str, str] = ("ANC_A", "ANC_B"),
    top_k: int = 10,
    rng: np.random.Generator,
    n_draws: int = 200,
    sensitivity_multipliers: Sequence[float] = (0.5, 1.0, 2.0),
) -> Result[CrossAncestryJaccardOut]:
    """Calibrated shared-prior cross-ancestry Jaccard null (VPVNP-HostCoup, Oai122)."""
    require_rng(rng)
    za = np.asarray(z_a, dtype=float)
    zb = np.asarray(z_b, dtype=float)
    if za.shape != zb.shape or za.ndim != 1:
        raise ValueError("z_a and z_b must be 1D arrays of identical length.")
    a_name, b_name = ancestry_names
    if a_name not in n_by_ancestry or b_name not in n_by_ancestry:
        raise ValueError(f"n_by_ancestry must contain both {a_name!r} and {b_name!r}.")
    n_a = int(n_by_ancestry[a_name])
    n_b = int(n_by_ancestry[b_name])
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Sample sizes in n_by_ancestry must be positive.")

    m = za.size
    if ld_a.total_variants != m or ld_b.total_variants != m:
        raise ValueError("BlockDiagonalLD total_variants must match length of z_a and z_b.")
    if not (1 <= top_k <= m):
        raise ValueError(f"top_k must lie in [1, {m}], got {top_k}.")

    flags: list[Flag] = []
    dt = deletion_trace_overlap_check(np.isfinite(za), np.isfinite(zb))
    if not dt.passed:
        flags.append(Flag(FlagCode.DELETION_TRACE_LOW_COVERAGE, {"coverage": dt.coverage}))

    # Calibrate per-SNP effect variance to match observed mean chi^2: E[z^2] = 1 + N * sigma^2
    mean_chi2_a = float(np.mean(za ** 2))
    mean_chi2_b = float(np.mean(zb ** 2))
    sig2_a = max(0.0, (mean_chi2_a - 1.0) / n_a)
    sig2_b = max(0.0, (mean_chi2_b - 1.0) / n_b)

    # Precompute block PSD square roots
    roots_a: list[np.ndarray] = []
    roots_b: list[np.ndarray] = []
    for blk in ld_a.blocks:
        r, fl = psd_sqrt(blk.matrix)
        roots_a.append(r)
        flags.extend(fl)
    for blk in ld_b.blocks:
        r, fl = psd_sqrt(blk.matrix)
        roots_b.append(r)
        flags.extend(fl)

    obs_j = _top_k_jaccard(za, zb, top_k)
    lineage = seed_lineage(rng)

    def _sim_mean_and_draws(mult: float) -> np.ndarray:
        draws = np.empty(n_draws, dtype=float)
        sd_a = math.sqrt(max(mult * n_a * sig2_a, 0.0))
        sd_b = math.sqrt(max(mult * n_b * sig2_b, 0.0))
        for d in range(n_draws):
            beta_shared = rng.normal(0.0, 1.0, size=m)
            sim_a = np.empty(m, dtype=float)
            sim_b = np.empty(m, dtype=float)
            off = 0
            for ra, rb in zip(roots_a, roots_b):
                k = ra.shape[0]
                ea = rng.normal(0.0, 1.0, size=k)
                eb = rng.normal(0.0, 1.0, size=k)
                sim_a[off : off + k] = ra @ (sd_a * beta_shared[off : off + k] + ea)
                sim_b[off : off + k] = rb @ (sd_b * beta_shared[off : off + k] + eb)
                off += k
            draws[d] = _top_k_jaccard(sim_a, sim_b, top_k)
        return draws

    main_draws = _sim_mean_and_draws(1.0)
    p_up = (int(np.sum(main_draws >= obs_j)) + 1.0) / (n_draws + 1.0)

    sens_grid: dict[str, float] = {}
    for mult in sensitivity_multipliers:
        if math.isclose(mult, 1.0):
            sens_grid["1.0x"] = float(np.mean(main_draws))
        else:
            sens_grid[f"{mult:.2g}x"] = float(np.mean(_sim_mean_and_draws(float(mult))))

    entry = cross_ancestry_jaccard_nulls.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=CrossAncestryJaccardOut(
            observed_jaccard=obs_j,
            null_mean_jaccard=float(np.mean(main_draws)),
            pvalue_upper=PValue.from_p(p_up, tail=Tail.UPPER),
            calibrated_sigma2_by_ancestry={a_name: sig2_a, b_name: sig2_b},
            sensitivity_grid=sens_grid,
            top_k=top_k,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.cross_ancestry.jaccard_nulls.cross_ancestry_jaccard_nulls",
            params={"top_k": top_k, "n_draws": n_draws, "n_by_ancestry": dict(n_by_ancestry)},
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/cross_ancestry@1",
    )

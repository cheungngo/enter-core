"""Confounder-signature residualization, LOGO polygenicity jackknife & Steiger Z-test — Layer 2.

Promoted from Study 086SvCp2 v5.0, 086SvE v4.0, and 086SvDp3 v3.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason, require_rng


@dataclass(frozen=True)
class ResidualizeOut:
    """Result of OLS confounder-signature residualization with bootstrap 95% CIs."""

    n_shared: int
    slope: Lifted[float]
    intercept: Lifted[float]
    corr_r: Lifted[float]
    corr_p: Lifted[float]
    residualized_z: dict[str, float]
    target_ci95: dict[str, tuple[float, float]]
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class LogoJackknifeOut:
    """Leave-One-Gene-Out (LOGO) jackknife polygenicity certificate."""

    n_genes: int
    full_stat: Lifted[float]
    worst_logo_stat: Lifted[float]
    top_driver_gene: str | None
    polygenic_pass: bool
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class SteigerOut:
    """Steiger (1980) Z-test for two dependent correlations sharing a common variable."""

    n: int
    r12: float
    r13: float
    r23: float
    z_stat: Lifted[float]
    p_value: Lifted[float]
    bar_increment: int = BAR_INCREMENT


@claim("META.RESIDUALIZE_SIGNATURE")
def residualize_confounder_signature(
    disease_z: Mapping[str, float],
    confounder_z: Mapping[str, float],
    *,
    target_genes: Sequence[str] = (),
    n_boot: int = 500,
    rng: np.random.Generator | None = None,
) -> ResidualizeOut:
    """Regress disease gene Z-scores on a confounder signature (e.g. chronic antipsychotic DE)."""
    gen = require_rng(rng)
    shared = [
        g for g in confounder_z
        if g in disease_z and math.isfinite(float(disease_z[g])) and math.isfinite(float(confounder_z[g]))
    ]
    if len(shared) < 6:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return ResidualizeOut(len(shared), miss, miss, miss, miss, dict(disease_z), {})

    x = np.array([float(confounder_z[g]) for g in shared], dtype=np.float64)
    y = np.array([float(disease_z[g]) for g in shared], dtype=np.float64)
    if float(np.std(x)) <= 1e-10:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return ResidualizeOut(len(shared), miss, miss, miss, miss, dict(disease_z), {})

    lr = stats.linregress(x, y)
    slope, intercept, r_val, p_val = float(lr.slope), float(lr.intercept), float(lr.rvalue), float(lr.pvalue)

    resid_map = {str(k): float(v) for k, v in disease_z.items()}
    for g in shared:
        resid_map[g] = float(float(disease_z[g]) - (intercept + slope * float(confounder_z[g])))

    ci_map: dict[str, tuple[float, float]] = {}
    if target_genes and n_boot >= 50:
        n_s = len(shared)
        boot_slopes: list[float] = []
        boot_ints: list[float] = []
        for _ in range(n_boot):
            idx = gen.integers(0, n_s, size=n_s)
            xb, yb = x[idx], y[idx]
            if float(np.std(xb)) > 1e-8:
                lrb = stats.linregress(xb, yb)
                boot_slopes.append(float(lrb.slope))
                boot_ints.append(float(lrb.intercept))
        if len(boot_slopes) >= 20:
            sb_arr = np.asarray(boot_slopes, dtype=np.float64)
            ib_arr = np.asarray(boot_ints, dtype=np.float64)
            for tg in target_genes:
                if tg in disease_z and tg in confounder_z:
                    vals = float(disease_z[tg]) - (ib_arr + sb_arr * float(confounder_z[tg]))
                    ci_map[str(tg)] = (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))

    return ResidualizeOut(
        n_shared=len(shared),
        slope=Lifted.of(round(slope, 5)),
        intercept=Lifted.of(round(intercept, 5)),
        corr_r=Lifted.of(round(r_val, 5)),
        corr_p=Lifted.of(p_val),
        residualized_z=resid_map,
        target_ci95=ci_map,
        bar_increment=BAR_INCREMENT,
    )


@claim("META.LOGO_JACKKNIFE")
def leave_one_gene_out_jackknife(
    genes: Sequence[str],
    z_a: Sequence[float],
    z_b: Sequence[float] | None = None,
    *,
    min_abs_threshold: float = 2.0,
) -> LogoJackknifeOut:
    """Leave-One-Gene-Out (LOGO) jackknife on Stouffer Z (1-sample) or paired t-stat (2-sample)."""
    g_list = [str(g) for g in genes]
    a_arr = np.asarray(z_a, dtype=np.float64)
    if z_b is None:
        fin = np.isfinite(a_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok = a_arr[fin]
        if a_ok.size < 3:
            miss = Lifted.missing(MissingReason.UNDERPOWERED)
            return LogoJackknifeOut(int(a_ok.size), miss, miss, None, False)
        full_s = float(np.sum(a_ok) / math.sqrt(a_ok.size))
        logo_stats = [
            (g_ok[k], float(np.sum(np.delete(a_ok, k)) / math.sqrt(a_ok.size - 1)))
            for k in range(a_ok.size)
        ]
    else:
        b_arr = np.asarray(z_b, dtype=np.float64)
        if len(b_arr) != len(a_arr):
            miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
            return LogoJackknifeOut(0, miss, miss, None, False)
        fin = np.isfinite(a_arr) & np.isfinite(b_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok, b_ok = a_arr[fin], b_arr[fin]
        if a_ok.size < 3:
            miss = Lifted.missing(MissingReason.UNDERPOWERED)
            return LogoJackknifeOut(int(a_ok.size), miss, miss, None, False)
        full_s = float(stats.ttest_rel(a_ok, b_ok).statistic)
        logo_stats = [
            (g_ok[k], float(stats.ttest_rel(np.delete(a_ok, k), np.delete(b_ok, k)).statistic))
            for k in range(a_ok.size)
        ]

    worst_g, worst_s = min(logo_stats, key=lambda kv: abs(kv[1]))
    poly_pass = bool(math.isfinite(full_s) and math.isfinite(worst_s) and abs(worst_s) >= min_abs_threshold and (full_s * worst_s > 0.0))
    return LogoJackknifeOut(
        n_genes=len(g_ok),
        full_stat=Lifted.of(round(full_s, 4)),
        worst_logo_stat=Lifted.of(round(worst_s, 4)),
        top_driver_gene=worst_g,
        polygenic_pass=poly_pass,
        bar_increment=BAR_INCREMENT,
    )


@claim("META.STEIGER_DEPENDENT_R")
def steiger_dependent_r_test(r12: float, r13: float, r23: float, n: int) -> SteigerOut:
    """Steiger (1980) Z-test comparing two dependent correlations sharing variable 1."""
    if n < 4 or not all(math.isfinite(v) and abs(v) < 1.0 for v in (r12, r13, r23)):
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return SteigerOut(n, r12, r13, r23, miss, miss)
    z12 = math.atanh(r12)
    z13 = math.atanh(r13)
    rm2 = 0.5 * (r12 * r12 + r13 * r13)
    denom = max(1.0 - rm2, 1e-12)
    f_val = min((1.0 - r23) / (2.0 * denom), 1.0 / denom)
    h_val = (1.0 - f_val * rm2) / (denom * denom)
    se = math.sqrt(max(2.0 * (1.0 - r23) * h_val / max(n - 3, 1), 1e-12))
    z_stat = (z12 - z13) / se
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return SteigerOut(n, r12, r13, r23, Lifted.of(round(z_stat, 4)), Lifted.of(p_val))

"""Confounder-signature residualization, LOGO polygenicity jackknife & Steiger Z-test — Layer 2.

Promoted from Study 086SvCp2 v5.0, 086SvE v4.0, and 086SvDp3 v3.0 (package provenance only).
v0.5.0: Robust Huber IRLS default (Dual-Ledger-DM-Mind-Obs-A/B) and fail-closed
empty residualized_z when under-powered (< 6 shared genes) or degenerate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason, require_rng


@dataclass(frozen=True)
class ResidualizeOut:
    """Result of confounder-signature residualization with bootstrap 95% CIs."""

    n_shared: int
    slope: Lifted[float]
    intercept: Lifted[float]
    corr_r: Lifted[float]
    corr_p: Lifted[float]
    residualized_z: dict[str, float]
    target_ci95: dict[str, tuple[float, float]]
    residualized: bool = True
    estimator: str = "huber_irls"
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


def _fit_huber_line(x: np.ndarray, y: np.ndarray, *, c: float = 1.345, max_iter: int = 25) -> tuple[float, float]:
    """Iteratively reweighted least squares (Huber M-estimator) for y ~ intercept + slope * x."""
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_iter):
        resid = y - X @ beta
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = max(1.4826 * mad, 1e-6)
        u = np.abs(resid) / scale
        w = np.where(u <= c, 1.0, c / np.maximum(u, 1e-12))
        Xw = X * w[:, None]
        yw = y * w
        beta_new, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        if float(np.max(np.abs(beta_new - beta))) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    return float(beta[1]), float(beta[0])


@claim("META.RESIDUALIZE_SIGNATURE")
def residualize_confounder_signature(
    disease_z: Mapping[str, float],
    confounder_z: Mapping[str, float],
    *,
    target_genes: Sequence[str] = (),
    n_boot: int = 500,
    robust: bool = True,
    rng: np.random.Generator | None = None,
) -> ResidualizeOut:
    """Regress disease gene Z-scores on a confounder signature (e.g. chronic antipsychotic DE).

    Fails closed (returns empty ``residualized_z`` and ``residualized=False``) when
    fewer than 6 shared finite genes exist or confounder variance vanishes.
    """
    gen = require_rng(rng)
    shared = [
        g for g in confounder_z
        if g in disease_z and math.isfinite(float(disease_z[g])) and math.isfinite(float(confounder_z[g]))
    ]
    est_name = "huber_irls" if robust else "ols"
    if len(shared) < 6:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return ResidualizeOut(len(shared), miss, miss, miss, miss, {}, {}, False, est_name)

    x = np.array([float(confounder_z[g]) for g in shared], dtype=np.float64)
    y = np.array([float(disease_z[g]) for g in shared], dtype=np.float64)
    if float(np.std(x)) <= 1e-10:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return ResidualizeOut(len(shared), miss, miss, miss, miss, {}, {}, False, est_name)

    lr = stats.linregress(x, y)
    r_val, p_val = float(lr.rvalue), float(lr.pvalue)
    if robust:
        slope, intercept = _fit_huber_line(x, y)
    else:
        slope, intercept = float(lr.slope), float(lr.intercept)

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
                if robust:
                    sb, ib = _fit_huber_line(xb, yb)
                else:
                    lrb = stats.linregress(xb, yb)
                    sb, ib = float(lrb.slope), float(lrb.intercept)
                boot_slopes.append(sb)
                boot_ints.append(ib)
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
        residualized=True,
        estimator=est_name,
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


def extract_stat_vector(
    records: Sequence[Mapping[str, Any]],
    *,
    gene_keys: Sequence[str] = ("gene", "gene_symbol", "symbol", "hgnc_symbol", "Gene"),
    stat_keys: Sequence[str] = ("beta_re", "AP_Z", "Z", "z", "logFC", "log2FoldChange", "beta", "t"),
    se_keys: Sequence[str] = ("se_re", "SE", "se", "stderr"),
    convert_beta_se_to_z: bool = False,
) -> tuple[dict[str, float], str]:
    """Extract a ``gene -> float`` stat mapping across heterogeneous bulk/snRNA-seq schemas."""
    out: dict[str, float] = {}
    matched_col = "NONE"
    for row in records:
        gene = ""
        for gk in gene_keys:
            if gk in row and row[gk] is not None and str(row[gk]).strip():
                gene = str(row[gk]).strip().upper()
                break
        if not gene:
            continue
        val = float("nan")
        col_used = ""
        for sk in stat_keys:
            if sk in row and row[sk] is not None:
                try:
                    val = float(row[sk])
                    col_used = sk
                    break
                except (TypeError, ValueError):
                    pass
        if not math.isfinite(val):
            continue
        if convert_beta_se_to_z and col_used in ("beta_re", "beta"):
            for sek in se_keys:
                if sek in row and row[sek] is not None:
                    try:
                        se_v = float(row[sek])
                        if math.isfinite(se_v) and se_v > 0.0:
                            val = val / se_v
                            col_used = f"{col_used}/{sek}"
                            break
                    except (TypeError, ValueError):
                        pass
        out[gene] = val
        if matched_col == "NONE" and col_used:
            matched_col = col_used
    return out, matched_col


def dual_cohort_confounder_residualize(
    *,
    target_by_gene: Mapping[str, float],
    confounder_by_gene: Mapping[str, float],
    cohort_maps: Mapping[str, Mapping[str, float]],
    rng: np.random.Generator,
    min_overlap: int = 5,
) -> dict[str, ResidualizeOut | None]:
    """Run confounder residualization side-by-side across multiple cohorts (e.g. bulk + snRNA-seq)."""
    results: dict[str, ResidualizeOut | None] = {}
    for cname, cmap in cohort_maps.items():
        common = sorted(set(target_by_gene.keys()) & set(confounder_by_gene.keys()) & set(cmap.keys()))
        if len(common) < min_overlap:
            results[cname] = None
            continue
        y = np.array([float(cmap[g]) for g in common], dtype=np.float64)
        x_conf = np.array([float(confounder_by_gene[g]) for g in common], dtype=np.float64)
        results[cname] = residualize_confounder_signature(y, x_conf, rng=rng)
    return results

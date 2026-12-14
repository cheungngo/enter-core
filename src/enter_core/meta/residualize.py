"""Confounder-signature residualization, LOGO deletion stability & Steiger dependent-r test — Layer 2.

Implements EC-017 through EC-024, EC-045 through EC-058, and EC-028:
- Correct Huber IRLS weighting using sqrt(w) so objective minimizes sum_i w_i (y_i - x_i^T beta)^2.
- Explicit RobustRegressionResult with convergence, iterations, scale, and estimating equation norm.
- Strict separation of adjusted residuals (shared genes only) from unadjusted unmatched genes.
- O(n) 1-sample LOGO deletion stability checking ALL deletion signs (fixes EC-021 counterexample).
- Steiger dependent-correlation test with full 3x3 joint correlation matrix PSD validation (EC-023).
- Scale-typed statistic extraction preventing silent mixing of beta/Z/logFC/t (EC-024).
- Full float64 precision (zero internal rounding).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from enter_core.claims import claim
from enter_core.types import (
    BAR_INCREMENT,
    GateOutcome,
    Lifted,
    MissingReason,
    StatisticScale,
    require_rng,
)


@dataclass(frozen=True, slots=True)
class RobustRegressionResult:
    """Diagnostics for Huber IRLS or OLS linear regression (EC-018, EC-046)."""

    coefficients: tuple[float, float]  # (intercept, slope)
    converged: bool
    iterations: int
    rank: int
    condition_number: Lifted[float]
    scale: Lifted[float]
    scale_method: str
    estimating_equation_norm: Lifted[float]
    fraction_downweighted: Lifted[float]
    estimator: str
    fit_status: str


@dataclass(frozen=True)
class ResidualizeOut:
    """Result of confounder-signature residualization with bootstrap 95% CIs.

    ``residualized_z`` contains ONLY adjusted (shared) features so unadjusted original
    statistics are never mixed into adjusted output (EC-019).
    """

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
    unadjusted_genes: tuple[str, ...] = ()
    fit: RobustRegressionResult | None = None
    n_boot_requested: int = 0
    n_boot_valid: int = 0
    n_boot_nonconverged: int = 0


@dataclass(frozen=True)
class LogoJackknifeOut:
    """Leave-One-Gene-Out (LOGO) single-feature deletion stability certificate (EC-021, EC-022)."""

    n_genes: int
    full_stat: Lifted[float]
    worst_logo_stat: Lifted[float]
    top_driver_gene: str | None
    polygenic_pass: bool
    bar_increment: int = BAR_INCREMENT
    all_signs_consistent: Lifted[bool] = Lifted.missing(MissingReason.NOT_EVALUATED)
    n_sign_reversals: int = 0
    single_feature_deletion_stable: Lifted[bool] = Lifted.missing(MissingReason.NOT_EVALUATED)
    stability_outcome: GateOutcome = GateOutcome.UNDETERMINED


@dataclass(frozen=True)
class SteigerOut:
    """Steiger (1980) Z-test for two dependent correlations sharing a common variable (EC-023)."""

    n: int
    r12: float
    r13: float
    r23: float
    z_stat: Lifted[float]
    p_value: Lifted[float]
    bar_increment: int = BAR_INCREMENT
    joint_determinant: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)


def _fit_huber_line_detailed(
    x: np.ndarray,
    y: np.ndarray,
    *,
    c: float = 1.345,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> RobustRegressionResult:
    """True Huber M-estimator via IRLS with sqrt(w) weighting: min sum_i w_i (y_i - x_i^T beta)^2 (EC-017)."""
    X = np.column_stack([np.ones_like(x), x])
    svals = np.linalg.svd(X, compute_uv=False)
    rank = int(np.sum(svals > max(X.shape) * np.finfo(np.float64).eps * (svals[0] if svals.size else 1.0)))
    cond = Lifted.of(float(svals[0] / svals[-1])) if svals[-1] > 0.0 else Lifted.missing(MissingReason.RANK_DEFICIENT)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    mad = float(np.median(np.abs(resid - np.median(resid))))
    if mad <= 1e-12:
        # Exact linear fit (zero residual variation)
        return RobustRegressionResult(
            coefficients=(float(beta[0]), float(beta[1])),
            converged=True,
            iterations=0,
            rank=rank,
            condition_number=cond,
            scale=Lifted.of(0.0),
            scale_method="mad_1.4826",
            estimating_equation_norm=Lifted.of(0.0),
            fraction_downweighted=Lifted.of(0.0),
            estimator="huber_irls",
            fit_status="EXACT_FIT",
        )

    converged = False
    iters = 0
    scale = 1.4826 * mad
    w = np.ones_like(y)
    for it in range(1, max_iter + 1):
        iters = it
        resid = y - X @ beta
        mad_it = float(np.median(np.abs(resid - np.median(resid))))
        scale = 1.4826 * mad_it
        if scale <= 1e-12:
            converged = True
            w = np.ones_like(y)
            break
        u = np.abs(resid) / scale
        w = np.where(u <= c, 1.0, c / np.maximum(u, 1e-12))
        sqrt_w = np.sqrt(w)
        Xw = X * sqrt_w[:, None]
        yw = y * sqrt_w
        beta_new, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        if float(np.max(np.abs(beta_new - beta))) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    resid_final = y - X @ beta
    if scale > 1e-12:
        psi = np.clip(resid_final / scale, -c, c)
        est_eq_norm = Lifted.of(float(np.linalg.norm(X.T @ psi)))
        frac_dw = Lifted.of(float(np.mean(np.abs(resid_final) / scale > c)))
        scale_l = Lifted.of(scale)
        status = "CONVERGED" if converged else "NONCONVERGED"
    else:
        est_eq_norm = Lifted.of(0.0)
        frac_dw = Lifted.of(0.0)
        scale_l = Lifted.of(0.0)
        status = "EXACT_FIT"

    return RobustRegressionResult(
        coefficients=(float(beta[0]), float(beta[1])),
        converged=converged,
        iterations=iters,
        rank=rank,
        condition_number=cond,
        scale=scale_l,
        scale_method="mad_1.4826",
        estimating_equation_norm=est_eq_norm,
        fraction_downweighted=frac_dw,
        estimator="huber_irls",
        fit_status=status,
    )


def _fit_huber_line(x: np.ndarray, y: np.ndarray, *, c: float = 1.345, max_iter: int = 50) -> tuple[float, float]:
    """Return (slope, intercept) from properly sqrt(w)-weighted Huber IRLS."""
    res = _fit_huber_line_detailed(x, y, c=c, max_iter=max_iter)
    return res.coefficients[1], res.coefficients[0]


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
    """Regress disease gene statistics on a confounder signature (Huber IRLS default, OLS optional).

    Fails closed when fewer than 6 shared finite genes exist or confounder variance vanishes.
    ``residualized_z`` contains ONLY adjusted shared genes (EC-019); unmatched genes are
    recorded in ``unadjusted_genes`` and never mixed into adjusted output.
    """
    gen = require_rng(rng)
    shared = [
        str(g)
        for g in confounder_z
        if g in disease_z and math.isfinite(float(disease_z[g])) and math.isfinite(float(confounder_z[g]))
    ]
    shared_set = set(shared)
    unadjusted = tuple(sorted(str(k) for k in disease_z if str(k) not in shared_set))
    est_name = "huber_irls" if robust else "ols"
    if len(shared) < 6:
        miss = Lifted.missing(MissingReason.UNDERPOWERED)
        return ResidualizeOut(
            len(shared), miss, miss, miss, miss, {}, {}, False, est_name, BAR_INCREMENT, unadjusted, None, n_boot, 0, 0
        )

    x = np.array([float(confounder_z[g]) for g in shared], dtype=np.float64)
    y = np.array([float(disease_z[g]) for g in shared], dtype=np.float64)
    if float(np.std(x)) <= 1e-10:
        miss = Lifted.missing(MissingReason.ZERO_VARIANCE)
        return ResidualizeOut(
            len(shared), miss, miss, miss, miss, {}, {}, False, est_name, BAR_INCREMENT, unadjusted, None, n_boot, 0, 0
        )

    lr = stats.linregress(x, y)
    r_val, p_val = float(lr.rvalue), float(lr.pvalue)
    if robust:
        fit_res = _fit_huber_line_detailed(x, y)
        intercept, slope = fit_res.coefficients
    else:
        slope, intercept = float(lr.slope), float(lr.intercept)
        X = np.column_stack([np.ones_like(x), x])
        svals = np.linalg.svd(X, compute_uv=False)
        cond = Lifted.of(float(svals[0] / svals[-1])) if svals[-1] > 0.0 else Lifted.missing(MissingReason.RANK_DEFICIENT)
        resid_ols = y - (intercept + slope * x)
        fit_res = RobustRegressionResult(
            coefficients=(intercept, slope),
            converged=True,
            iterations=1,
            rank=2,
            condition_number=cond,
            scale=Lifted.of(float(np.std(resid_ols, ddof=2))) if len(shared) > 2 else Lifted.missing(MissingReason.UNDERPOWERED),
            scale_method="ols_rmse",
            estimating_equation_norm=Lifted.of(float(np.linalg.norm(X.T @ resid_ols))),
            fraction_downweighted=Lifted.of(0.0),
            estimator="ols",
            fit_status="CONVERGED",
        )

    # EC-019: adjusted output contains ONLY shared adjusted genes (never unadjusted unmatched values)
    resid_map: dict[str, float] = {
        g: float(float(disease_z[g]) - (intercept + slope * float(confounder_z[g])))
        for g in shared
    }

    ci_map: dict[str, tuple[float, float]] = {}
    n_boot_valid = 0
    n_boot_nonconv = 0
    if target_genes and n_boot >= 50:
        n_s = len(shared)
        boot_slopes: list[float] = []
        boot_ints: list[float] = []
        for _ in range(n_boot):
            idx = gen.integers(0, n_s, size=n_s)
            xb, yb = x[idx], y[idx]
            if float(np.std(xb)) > 1e-8:
                if robust:
                    bf = _fit_huber_line_detailed(xb, yb)
                    if not bf.converged:
                        n_boot_nonconv += 1
                    ib, sb = bf.coefficients
                else:
                    lrb = stats.linregress(xb, yb)
                    sb, ib = float(lrb.slope), float(lrb.intercept)
                boot_slopes.append(sb)
                boot_ints.append(ib)
                n_boot_valid += 1
        if len(boot_slopes) >= 20:
            sb_arr = np.asarray(boot_slopes, dtype=np.float64)
            ib_arr = np.asarray(boot_ints, dtype=np.float64)
            for tg in target_genes:
                if tg in disease_z and tg in confounder_z:
                    vals = float(disease_z[tg]) - (ib_arr + sb_arr * float(confounder_z[tg]))
                    ci_map[str(tg)] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

    return ResidualizeOut(
        n_shared=len(shared),
        slope=Lifted.of(slope),
        intercept=Lifted.of(intercept),
        corr_r=Lifted.of(r_val),
        corr_p=Lifted.of(p_val),
        residualized_z=resid_map,
        target_ci95=ci_map,
        residualized=True,
        estimator=est_name,
        bar_increment=BAR_INCREMENT,
        unadjusted_genes=unadjusted,
        fit=fit_res,
        n_boot_requested=n_boot if target_genes else 0,
        n_boot_valid=n_boot_valid,
        n_boot_nonconverged=n_boot_nonconv,
    )


@claim("META.LOGO_JACKKNIFE")
def leave_one_gene_out_jackknife(
    genes: Sequence[str],
    z_a: Sequence[float],
    z_b: Sequence[float] | None = None,
    *,
    min_abs_threshold: float = 2.0,
) -> LogoJackknifeOut:
    """Leave-One-Gene-Out (LOGO) single-feature deletion stability (EC-021, EC-022, EC-055).

    Uses O(n) sufficient-statistic deletions for 1-sample Stouffer Z and checks EVERY
    deletion for sign consistency against the full statistic. Invalid/underpowered inputs
    return ``stability_outcome = GateOutcome.UNDETERMINED`` and ``Lifted.missing``.
    """
    g_list = [str(g) for g in genes]
    a_arr = np.asarray(z_a, dtype=np.float64)
    if len(g_list) != a_arr.size:
        miss = Lifted.missing(MissingReason.INVALID_INPUT)
        return LogoJackknifeOut(
            0, miss, miss, None, False, BAR_INCREMENT, miss, 0, miss, GateOutcome.INVALID_INPUT
        )

    if z_b is None:
        fin = np.isfinite(a_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok = a_arr[fin]
        if a_ok.size < 3:
            miss = Lifted.missing(MissingReason.UNDERPOWERED)
            return LogoJackknifeOut(
                int(a_ok.size), miss, miss, None, False, BAR_INCREMENT, miss, 0, miss, GateOutcome.UNDETERMINED
            )
        total = float(np.sum(a_ok))
        n = int(a_ok.size)
        full_s = total / math.sqrt(n)
        inv_sqrt_nm1 = 1.0 / math.sqrt(n - 1)
        logo_vals = (total - a_ok) * inv_sqrt_nm1
        logo_stats = [(g_ok[k], float(logo_vals[k])) for k in range(n)]
    else:
        b_arr = np.asarray(z_b, dtype=np.float64)
        if len(b_arr) != len(a_arr):
            miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
            return LogoJackknifeOut(
                0, miss, miss, None, False, BAR_INCREMENT, miss, 0, miss, GateOutcome.INVALID_INPUT
            )
        fin = np.isfinite(a_arr) & np.isfinite(b_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok, b_ok = a_arr[fin], b_arr[fin]
        if a_ok.size < 3:
            miss = Lifted.missing(MissingReason.UNDERPOWERED)
            return LogoJackknifeOut(
                int(a_ok.size), miss, miss, None, False, BAR_INCREMENT, miss, 0, miss, GateOutcome.UNDETERMINED
            )
        full_s = float(stats.ttest_rel(a_ok, b_ok).statistic)
        logo_stats = [
            (g_ok[k], float(stats.ttest_rel(np.delete(a_ok, k), np.delete(b_ok, k)).statistic))
            for k in range(a_ok.size)
        ]

    if not math.isfinite(full_s) or any(not math.isfinite(s) for _, s in logo_stats):
        miss = Lifted.missing(MissingReason.NON_FINITE)
        return LogoJackknifeOut(
            len(g_ok),
            Lifted.of(full_s) if math.isfinite(full_s) else miss,
            miss,
            None,
            False,
            BAR_INCREMENT,
            miss,
            0,
            miss,
            GateOutcome.UNDETERMINED,
        )

    worst_g, worst_s = min(logo_stats, key=lambda kv: abs(kv[1]))
    n_reversals = sum(1 for _, s in logo_stats if full_s * s <= 0.0)
    all_consistent = (n_reversals == 0) and (full_s != 0.0)
    stable = bool(all_consistent and abs(worst_s) >= min_abs_threshold)
    outcome = GateOutcome.PASSED if stable else GateOutcome.FAILED
    return LogoJackknifeOut(
        n_genes=len(g_ok),
        full_stat=Lifted.of(full_s),
        worst_logo_stat=Lifted.of(worst_s),
        top_driver_gene=worst_g,
        polygenic_pass=stable,
        bar_increment=BAR_INCREMENT,
        all_signs_consistent=Lifted.of_bool(all_consistent),
        n_sign_reversals=n_reversals,
        single_feature_deletion_stable=Lifted.of_bool(stable),
        stability_outcome=outcome,
    )


@claim("META.STEIGER_DEPENDENT_R")
def steiger_dependent_r_test(r12: float, r13: float, r23: float, n: int) -> SteigerOut:
    """Steiger (1980) Z-test comparing two dependent correlations with 3x3 joint PSD validation (EC-023)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 4:
        miss = Lifted.missing(MissingReason.UNDERPOWERED if isinstance(n, (int, np.integer)) else MissingReason.INVALID_INPUT)
        return SteigerOut(int(n) if isinstance(n, (int, np.integer)) else 0, r12, r13, r23, miss, miss)
    if not all(math.isfinite(v) and abs(v) < 1.0 for v in (r12, r13, r23)):
        miss = Lifted.missing(MissingReason.INVALID_CORRELATION)
        return SteigerOut(int(n), r12, r13, r23, miss, miss)

    # EC-023: Validate joint 3x3 correlation matrix positive definiteness
    det_r = 1.0 + 2.0 * r12 * r13 * r23 - r12 * r12 - r13 * r13 - r23 * r23
    if not math.isfinite(det_r) or det_r <= 0.0:
        miss = Lifted.missing(MissingReason.INVALID_CORRELATION)
        return SteigerOut(int(n), r12, r13, r23, miss, miss, BAR_INCREMENT, Lifted.of(det_r) if math.isfinite(det_r) else miss)

    z12 = math.atanh(r12)
    z13 = math.atanh(r13)
    rm2 = 0.5 * (r12 * r12 + r13 * r13)
    denom = 1.0 - rm2
    if denom <= 0.0:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return SteigerOut(int(n), r12, r13, r23, miss, miss, BAR_INCREMENT, Lifted.of(det_r))

    f_val = min((1.0 - r23) / (2.0 * denom), 1.0 / denom)
    h_val = (1.0 - f_val * rm2) / (denom * denom)
    var_z = 2.0 * (1.0 - r23) * h_val / (int(n) - 3)
    if not math.isfinite(var_z) or var_z <= 0.0:
        miss = Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
        return SteigerOut(int(n), r12, r13, r23, miss, miss, BAR_INCREMENT, Lifted.of(det_r))

    se = math.sqrt(var_z)
    z_stat = (z12 - z13) / se
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return SteigerOut(int(n), r12, r13, r23, Lifted.of(z_stat), Lifted.of(p_val), BAR_INCREMENT, Lifted.of(det_r))


_COLUMN_SCALE_MAP: dict[str, StatisticScale] = {
    "beta_re": StatisticScale.BETA,
    "beta": StatisticScale.BETA,
    "AP_Z": StatisticScale.Z_SCORE,
    "Z": StatisticScale.Z_SCORE,
    "z": StatisticScale.Z_SCORE,
    "logFC": StatisticScale.LOG_FOLD_CHANGE,
    "log2FoldChange": StatisticScale.LOG_FOLD_CHANGE,
    "t": StatisticScale.T_STATISTIC,
}


def extract_stat_vector(
    records: Sequence[Mapping[str, Any]],
    *,
    gene_keys: Sequence[str] = ("gene", "gene_symbol", "symbol", "hgnc_symbol", "Gene"),
    stat_keys: Sequence[str] = ("beta_re", "AP_Z", "Z", "z", "logFC", "log2FoldChange", "beta", "t"),
    se_keys: Sequence[str] = ("se_re", "SE", "se", "stderr"),
    convert_beta_se_to_z: bool = False,
    strict_single_scale: bool = False,
) -> tuple[dict[str, float], str]:
    """Extract a ``gene -> float`` stat mapping with statistical scale protection (EC-024, EC-058).

    When ``convert_beta_se_to_z=True`` and a beta row lacks a valid positive SE, the row is
    omitted rather than silently emitting the raw unstandardized beta under a Z-score label.
    When ``strict_single_scale=True``, raises ``ValueError`` if multiple distinct statistical
    scales would be mixed into the same output vector.
    """
    out: dict[str, float] = {}
    matched_col = "NONE"
    scales_seen: set[StatisticScale] = set()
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
        row_scale = _COLUMN_SCALE_MAP.get(col_used, StatisticScale.UNKNOWN)
        if convert_beta_se_to_z and col_used in ("beta_re", "beta"):
            converted = False
            for sek in se_keys:
                if sek in row and row[sek] is not None:
                    try:
                        se_v = float(row[sek])
                        if math.isfinite(se_v) and se_v > 0.0:
                            val = val / se_v
                            col_used = f"{col_used}/{sek}"
                            row_scale = StatisticScale.Z_SCORE
                            converted = True
                            break
                    except (TypeError, ValueError):
                        pass
            if not converted:
                # Never emit raw beta under a requested Z-score conversion (EC-024)
                continue
        if strict_single_scale and scales_seen and row_scale not in scales_seen:
            raise ValueError(
                f"Statistical scale mixing detected for gene {gene!r}: "
                f"existing={[s.value for s in scales_seen]}, new={row_scale.value}"
            )
        scales_seen.add(row_scale)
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
    min_overlap: int = 6,
) -> dict[str, ResidualizeOut | None]:
    """Run confounder residualization side-by-side across multiple cohorts (e.g. bulk + snRNA-seq)."""
    results: dict[str, ResidualizeOut | None] = {}
    for cname, cmap in cohort_maps.items():
        common = sorted(set(target_by_gene.keys()) & set(confounder_by_gene.keys()) & set(cmap.keys()))
        if len(common) < min_overlap:
            results[cname] = None
            continue
        sub_y = {g: float(cmap[g]) for g in common}
        sub_conf = {g: float(confounder_by_gene[g]) for g in common}
        results[cname] = residualize_confounder_signature(sub_y, sub_conf, rng=rng)
    return results

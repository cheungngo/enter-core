"""Meta-analytic heterogeneity statistics: Q, generalized Q, I^2, PM/REML tau^2, prediction interval."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, t as student_t

from enter_core.claims.decorators import claim
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class HeterogeneityStats:
    q_stat: float
    q_df: int
    q_pvalue: float
    i2: float
    tau2: float


def paule_mandel_tau2(betas: np.ndarray, variances: np.ndarray, *, max_iter: int = 200, tol: float = 1e-12) -> float:
    """Paule-Mandel (1982) empirical Bayes estimator for between-study variance tau^2."""
    k = len(betas)
    if k <= 1:
        return 0.0

    def q_gen(tau2: float) -> float:
        w = 1.0 / (variances + tau2)
        mu = float(np.sum(w * betas) / np.sum(w))
        return float(np.sum(w * (betas - mu) ** 2))

    if q_gen(0.0) <= k - 1:
        return 0.0

    tau2 = 0.0
    for _ in range(max_iter):
        w = 1.0 / (variances + tau2)
        sum_w = float(np.sum(w))
        mu = float(np.sum(w * betas) / sum_w)
        resid2 = (betas - mu) ** 2
        f_val = float(np.sum(w * resid2) - (k - 1))
        if abs(f_val) <= tol:
            break
        # Derivative df/dtau2 = -sum(w^2 * resid2)
        deriv = float(np.sum((w ** 2) * resid2))
        if deriv <= 0.0:
            break
        step = f_val / deriv
        tau2_new = max(0.0, tau2 + step)
        if abs(tau2_new - tau2) <= tol * max(1.0, tau2):
            tau2 = tau2_new
            break
        tau2 = tau2_new
    return float(max(0.0, tau2))


def reml_tau2(betas: np.ndarray, variances: np.ndarray) -> float:
    """Restricted Maximum Likelihood (REML) estimator for tau^2."""
    k = len(betas)
    if k <= 1:
        return 0.0
    hi = max(10.0 * float(np.var(betas, ddof=1)), 10.0 * float(np.max(variances)), 1.0)

    def neg_reml_ll(tau2: float) -> float:
        vi = variances + tau2
        w = 1.0 / vi
        sum_w = float(np.sum(w))
        mu = float(np.sum(w * betas) / sum_w)
        return 0.5 * (
            float(np.sum(np.log(vi)))
            + math.log(sum_w)
            + float(np.sum(w * (betas - mu) ** 2))
        )

    res = minimize_scalar(neg_reml_ll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-12})
    return float(max(0.0, res.x))


def compute_heterogeneity(
    betas: np.ndarray,
    variances: np.ndarray,
    *,
    tau2: float,
    v_inv: np.ndarray | None = None,
    mu_gls: float | None = None,
) -> HeterogeneityStats:
    """Compute Cochran's Q (or generalized Q for GLS), I^2, and tau^2."""
    k = len(betas)
    df = max(0, k - 1)
    if df == 0:
        return HeterogeneityStats(q_stat=0.0, q_df=0, q_pvalue=1.0, i2=0.0, tau2=0.0)

    if v_inv is not None and mu_gls is not None:
        r = betas - mu_gls
        q_val = float(r @ v_inv @ r)
    else:
        w0 = 1.0 / variances
        mu0 = float(np.sum(w0 * betas) / np.sum(w0))
        q_val = float(np.sum(w0 * (betas - mu0) ** 2))

    q_val = max(0.0, q_val)
    q_p = float(chi2.sf(q_val, df))
    i2 = max(0.0, (q_val - df) / q_val) if q_val > 0.0 else 0.0
    return HeterogeneityStats(q_stat=q_val, q_df=df, q_pvalue=q_p, i2=i2, tau2=tau2)


def prediction_interval(
    mu: float, se_mu: float, tau2: float, k: int, *, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Random-effects prediction interval using Student-t with k - 2 degrees of freedom."""
    if k < 3:
        return None
    crit = float(student_t.ppf(1.0 - alpha / 2.0, df=k - 2))
    half = crit * math.sqrt(tau2 + se_mu * se_mu)
    return (mu - half, mu + half)


@dataclass(frozen=True, slots=True)
class MomentQuotientOut:
    kurtosis_quotient: Lifted[float]
    normal_baseline: float
    outlier_indices: tuple[int, ...]
    max_abs_std_resid: float
    outlier_flagged: bool


@claim("META.MOMENT_QUOTIENT")
def moment_quotient_outlier_screen(
    betas: np.ndarray,
    variances: np.ndarray,
    *,
    quotient_threshold: float = 4.5,
    resid_z_threshold: float = 3.0,
) -> Result[MomentQuotientOut]:
    """X-Source-Selector-B / X-Moment-Quotient-GS-A fourth-to-second moment quotient outlier screen.

    Computes the standardized-residual moment quotient Q_42 = mean(r_i^4) / (mean(r_i^2)^2)
    (which equals 3.0 for an uncontaminated Gaussian ensemble) and flags cohorts whose
    standardized residual exceeds resid_z_threshold when Q_42 > quotient_threshold.
    """
    b = np.asarray(betas, dtype=float)
    v = np.asarray(variances, dtype=float)
    if b.ndim != 1 or v.ndim != 1 or b.size != v.size or b.size < 3:
        raise ValueError("betas and variances must be 1D with equal length >= 3.")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(v)) and np.all(v > 0.0)):
        raise ValueError("betas must be finite and variances must be finite and > 0.")

    w = 1.0 / v
    mu = float(np.sum(w * b) / np.sum(w))
    std_r = (b - mu) / np.sqrt(v)
    m2 = float(np.mean(std_r ** 2))
    m4 = float(np.mean(std_r ** 4))
    q42_lv = Lifted.of(m4 / (m2 * m2)) if m2 > 1e-18 else Lifted.missing(MissingReason.NON_FINITE)
    max_r = float(np.max(np.abs(std_r)))
    outliers = tuple(int(i) for i in range(b.size) if abs(float(std_r[i])) >= resid_z_threshold)
    flagged = ((not q42_lv.is_missing) and (q42_lv.unwrap() > quotient_threshold)) or (len(outliers) > 0)

    flags: list[Flag] = []
    if flagged:
        flags.append(
            Flag(
                FlagCode.MOMENT_QUOTIENT_OUTLIER,
                {"kurtosis_quotient": (None if q42_lv.is_missing else q42_lv.unwrap()), "outlier_indices": list(outliers), "max_abs_std_resid": max_r},
            )
        )

    entry = moment_quotient_outlier_screen.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=MomentQuotientOut(
            kurtosis_quotient=q42_lv,
            normal_baseline=3.0,
            outlier_indices=outliers,
            max_abs_std_resid=max_r,
            outlier_flagged=flagged,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.heterogeneity.moment_quotient_outlier_screen",
            params={"quotient_threshold": quotient_threshold, "resid_z_threshold": resid_z_threshold},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/moment_quotient@1",
    )

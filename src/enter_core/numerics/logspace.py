"""Log-space numerical helpers and exact KL-Chernoff tail bounds (KL-Clamp-A; EC-021, EC-069)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import logsumexp as _scipy_logsumexp
from scipy.stats import chi2, norm

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Provenance, Result


def logaddexp(a: float, b: float) -> float:
    """Stable natural log of exp(a) + exp(b)."""
    if a == -math.inf:
        return float(b)
    if b == -math.inf:
        return float(a)
    m = max(a, b)
    return float(m + math.log1p(math.exp(-abs(a - b))))


def logdiffexp(a: float, b: float) -> float:
    """Stable natural log of exp(a) - exp(b) for a >= b (exact -inf when a == b; EC-021)."""
    if b == -math.inf:
        return float(a)
    if a == -math.inf:
        if b == -math.inf:
            return -math.inf
        raise ValueError(f"logdiffexp requires a >= b, got a={a}, b={b}")
    if a < b:
        if math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12):
            return -math.inf
        raise ValueError(f"logdiffexp requires a >= b, got a={a}, b={b}")
    if a == b:
        return -math.inf
    diff = b - a  # <= 0
    if diff < -0.6931471805599453:  # -ln(2)
        return float(a + math.log1p(-math.exp(diff)))
    return float(a + math.log(-math.expm1(diff)))


def log1mexp(x: float) -> float:
    """Stable natural log of 1 - exp(x) for x <= 0."""
    if x > 0.0:
        raise ValueError(f"log1mexp requires x <= 0, got {x}")
    if x == 0.0:
        return -math.inf
    if x == -math.inf:
        return 0.0
    if x < -0.6931471805599453:
        return float(math.log1p(-math.exp(x)))
    return float(math.log(-math.expm1(x)))


def logsumexp(a: Sequence[float] | np.ndarray) -> float:
    """Stable natural log of sum of exponentials."""
    arr = np.asarray(a, dtype=float)
    if arr.size == 0:
        raise ValueError("logsumexp requires a non-empty array.")
    return float(_scipy_logsumexp(arr))


def logmeanexp(a: Sequence[float] | np.ndarray) -> float:
    """Stable natural log of mean of exponentials."""
    arr = np.asarray(a, dtype=float)
    if arr.size == 0:
        raise ValueError("logmeanexp requires a non-empty array.")
    return float(_scipy_logsumexp(arr) - math.log(float(arr.size)))


def signed_logsumexp(log_abs: Sequence[float] | np.ndarray, signs: Sequence[float] | np.ndarray) -> tuple[float, int]:
    """Compute (log(|sum_i s_i * exp(a_i)|), sign) stably in log-space."""
    a = np.asarray(log_abs, dtype=float)
    s = np.asarray(signs, dtype=float)
    if a.size == 0 or a.size != s.size:
        raise ValueError("log_abs and signs must be non-empty arrays of equal length.")
    pos_mask = s > 0
    neg_mask = s < 0
    lp = float(_scipy_logsumexp(a[pos_mask])) if np.any(pos_mask) else -math.inf
    ln = float(_scipy_logsumexp(a[neg_mask])) if np.any(neg_mask) else -math.inf
    if lp == ln:
        return -math.inf, 0
    if lp > ln:
        return logdiffexp(lp, ln), 1
    return logdiffexp(ln, lp), -1


def log_norm_sf(z: float) -> float:
    """Natural log survival function log(1 - Phi(z)) for any finite z."""
    if not math.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    return float(min(0.0, float(norm.logsf(z))))


def two_sided_logp(z: float) -> float:
    """Exact two-sided normal log p-value log(2 * sf(|z|)) without ordinary underflow."""
    if not math.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    az = abs(float(z))
    if az == 0.0:
        return 0.0
    return float(min(0.0, math.log(2.0) + float(norm.logsf(az))))


def z_to_logp(z: float, *, two_sided: bool = True) -> float:
    """Convert finite Z-score to natural log p-value."""
    return two_sided_logp(z) if two_sided else log_norm_sf(z)


def logp_to_z(log_p: float, *, two_sided: bool = True) -> float:
    """Convert natural log p-value (<= 0) to positive Z magnitude stably in extreme tails."""
    if not math.isfinite(log_p) or log_p > 0.0:
        raise ValueError(f"log_p must be finite and <= 0, got {log_p!r}")
    if log_p == 0.0:
        return 0.0
    lp_one = log_p - math.log(2.0) if two_sided else log_p
    z = float(norm.isf(math.exp(lp_one))) if lp_one > -700.0 else float(-norm.ppf(0.0))
    if not math.isfinite(z) or lp_one <= -700.0:
        # Asymptotic Mill's ratio inversion for extreme tails (|Z| > 37)
        t = -2.0 * lp_one
        z = math.sqrt(t - math.log(math.pi * t))
        # One Newton refinement using log_norm_sf
        for _ in range(3):
            f_val = float(norm.logsf(z)) - lp_one
            df_val = -math.exp(-0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - float(norm.logsf(z)))
            if math.isfinite(df_val) and df_val != 0.0:
                z = max(0.0, z - f_val / df_val)
    return float(z)


def log_probability_ratio(log_num: float, log_den: float) -> float:
    """Return log(p_num / p_den) = log_num - log_den with finiteness validation."""
    if not (math.isfinite(log_num) and math.isfinite(log_den)):
        raise ValueError("log_num and log_den must be finite.")
    return float(log_num - log_den)


def log_chi2_sf(x: float, df: float) -> float:
    """Natural log survival function of chi-squared(df) at x >= 0."""
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f"x must be finite and >= 0, got {x!r}")
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError(f"df must be finite and > 0, got {df!r}")
    return float(min(0.0, float(chi2.logsf(x, df))))


@dataclass(frozen=True, slots=True)
class KLChernoffOut:
    """Output of exact binary KL-Chernoff tail bound (KL-Clamp-A)."""

    k: int
    n: int
    p_hat: float
    p0: float
    kl_divergence: float
    log_tail_bound: float
    tail_bound_pvalue: PValue


@claim("NUMERICS.KL_CHERNOFF")
def kl_chernoff_tail_bound(k: int, n: int, p0: float) -> Result[KLChernoffOut]:
    """Compute exact binary KL-Chernoff upper-tail log bound exp(-n * D_KL(k/n || p0))."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k must lie in [0, n], got k={k}, n={n}")
    if not (0.0 < p0 < 1.0):
        raise ValueError(f"p0 must lie in (0, 1), got {p0}")

    p_hat = k / n
    if p_hat <= p0:
        kl = 0.0
    elif k == n:
        kl = -math.log(p0)
    else:
        kl = p_hat * math.log(p_hat / p0) + (1.0 - p_hat) * math.log((1.0 - p_hat) / (1.0 - p0))

    log_bound = min(0.0, -n * kl)
    out = KLChernoffOut(
        k=k,
        n=n,
        p_hat=p_hat,
        p0=p0,
        kl_divergence=kl,
        log_tail_bound=log_bound,
        tail_bound_pvalue=PValue(log_bound, tail=Tail.UPPER),
    )
    entry = kl_chernoff_tail_bound.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=out,
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.logspace.kl_chernoff_tail_bound",
            params={"k": k, "n": n, "p0": p0},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/kl_chernoff@1",
    )

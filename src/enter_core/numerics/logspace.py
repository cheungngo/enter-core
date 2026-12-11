"""Log-space numerical helpers and exact KL-Chernoff tail bounds (KL-Clamp-A)."""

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


def logsumexp(a: Sequence[float] | np.ndarray) -> float:
    """Stable natural log of sum of exponentials."""
    arr = np.asarray(a, dtype=float)
    if arr.size == 0:
        raise ValueError("logsumexp requires a non-empty array.")
    return float(_scipy_logsumexp(arr))


def log_norm_sf(z: float) -> float:
    """Natural log survival function log(1 - Phi(z)) for any finite z."""
    if not math.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    return float(min(0.0, float(norm.logsf(z))))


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
    """Compute exact binary KL-Chernoff upper-tail log bound exp(-n * D_KL(k/n || p0)).

    Incorporates the KL-Clamp-A discipline: no tail-clamping to arbitrary epsilons;
    returns log-space bound directly.
    """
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

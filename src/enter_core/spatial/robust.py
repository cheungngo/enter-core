"""Weighted Huber IRLS regression with weighted MAD or Huber Proposal 2 scale."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Provenance, Result


class ScaleMethod(str, Enum):
    WEIGHTED_MAD = "WEIGHTED_MAD"
    PROPOSAL_2 = "PROPOSAL_2"


@dataclass(frozen=True, slots=True)
class HuberIRLSOut:
    coef: np.ndarray
    scale: float
    residuals: np.ndarray
    huber_weights: np.ndarray
    effective_weights: np.ndarray
    iterations: int
    converged: bool


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / float(np.sum(w))
    idx = int(np.searchsorted(cum, 0.5))
    return float(v[min(idx, len(v) - 1)])


def _weighted_mad(resid: np.ndarray, weights: np.ndarray) -> float:
    med = _weighted_median(resid, weights)
    abs_dev = np.abs(resid - med)
    mad = _weighted_median(abs_dev, weights)
    return max(1.4826 * mad, 1e-12)


@claim("SPATIAL.HUBER_IRLS")
def huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weights: np.ndarray | None = None,
    k_huber: float = 1.345,
    scale_method: ScaleMethod = ScaleMethod.WEIGHTED_MAD,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> Result[HuberIRLSOut]:
    """Fit weighted Huber M-estimator via IRLS."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X must be (N, p) and y must be (N,).")
    n, p = X_arr.shape
    if n <= p:
        raise ValueError(f"Need n > p for regression, got n={n}, p={p}.")
    sw = np.ones(n, dtype=float) if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if sw.shape != (n,) or np.any(sw < 0.0) or float(np.sum(sw)) <= 0.0:
        raise ValueError("sample_weights must be non-negative with positive sum.")

    # WLS initialization
    sw_sqrt = np.sqrt(sw)
    beta, *_ = np.linalg.lstsq(X_arr * sw_sqrt[:, None], y_arr * sw_sqrt, rcond=None)
    resid = y_arr - X_arr @ beta
    scale = _weighted_mad(resid, sw)

    # Huber Proposal 2 consistency factor E[psi_k(Z)^2] for Z ~ N(0,1)
    from scipy.stats import norm

    beta_prop2 = float(
        (2.0 * norm.cdf(k_huber) - 1.0)
        - 2.0 * k_huber * norm.pdf(k_huber)
        + 2.0 * (k_huber ** 2) * (1.0 - norm.cdf(k_huber))
    )

    converged = False
    iters = 0
    huber_w = np.ones(n, dtype=float)
    for it in range(1, max_iter + 1):
        iters = it
        resid = y_arr - X_arr @ beta
        if scale_method is ScaleMethod.WEIGHTED_MAD:
            scale = _weighted_mad(resid, sw)
        else:
            u = resid / max(scale, 1e-12)
            psi = np.clip(u, -k_huber, k_huber)
            w_norm = sw / float(np.sum(sw))
            s2 = float(np.sum(w_norm * (psi ** 2))) / max(beta_prop2 * (1.0 - p / n), 1e-12)
            scale = max(scale * math.sqrt(max(s2, 1e-12)), 1e-12)

        abs_u = np.abs(resid) / scale
        huber_w = np.where(abs_u <= k_huber, 1.0, k_huber / np.maximum(abs_u, 1e-15))
        eff_w = sw * huber_w
        eff_sqrt = np.sqrt(eff_w)
        beta_new, *_ = np.linalg.lstsq(X_arr * eff_sqrt[:, None], y_arr * eff_sqrt, rcond=None)
        if float(np.linalg.norm(beta_new - beta)) <= tol * max(1.0, float(np.linalg.norm(beta))):
            beta = beta_new
            converged = True
            break
        beta = beta_new

    resid = y_arr - X_arr @ beta
    eff_w = sw * huber_w
    entry = huber_irls.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=HuberIRLSOut(
            coef=beta,
            scale=scale,
            residuals=resid,
            huber_weights=huber_w,
            effective_weights=eff_w,
            iterations=iters,
            converged=converged,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.spatial.robust.huber_irls",
            params={"k_huber": k_huber, "scale_method": scale_method.value, "n": n, "p": p},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spatial_regression@1",
    )

"""Exact + log-space Cauchy Combination Test (ACAT) fixing A1-A4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.numerics.logspace import logsumexp
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class AcatOut:
    pvalue: PValue
    t_stat_log: float | None
    t_stat: float | None
    n_inputs: int
    n_capped_high: int


def _validate_weights(weights: Sequence[float] | None, n: int) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.shape[0] != n:
        raise ValueError(f"weights length {w.shape} does not match pvalues length {n}.")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite.")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative.")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("Sum of weights must be strictly positive.")
    return w / total


@claim("COMBINE.ACAT")
def acat(
    pvalues: Sequence[PValue],
    weights: Sequence[float] | None = None,
    *,
    p_max: float = 0.999,
) -> Result[AcatOut]:
    """Cauchy combination in exact + log space without tail underflow (Liu & Xie 2020)."""
    if len(pvalues) == 0:
        raise ValueError("acat requires at least one PValue.")
    if not (0.5 < p_max < 1.0):
        raise ValueError(f"p_max must lie in (0.5, 1.0), got {p_max}")
    for pv in pvalues:
        if not isinstance(pv, PValue):
            raise TypeError(f"acat requires PValue instances, got {type(pv).__name__}")

    logp = np.array([pv.logp for pv in pvalues], dtype=float)
    w = _validate_weights(weights, len(logp))
    # Drop zero-weight entries so log(w) is finite
    pos_mask = w > 0.0
    logp = logp[pos_mask]
    w = w[pos_mask]

    log_pmax = math.log(p_max)
    n_capped = int(np.sum(logp > log_pmax))
    logp = np.minimum(logp, log_pmax)

    small = logp < math.log(1e-15)
    t_reg = 0.0
    if np.any(~small):
        p_reg = np.exp(logp[~small])
        # Exact identity: tan((0.5 - p)*pi) = cot(pi*p) = 1 / tan(pi*p)
        t_reg = float(np.sum(w[~small] / np.tan(np.pi * p_reg)))

    if not np.any(small):
        # Exact survival function of standard Cauchy: P(C >= t) = atan2(1, t) / pi
        pm = math.atan2(1.0, t_reg) / math.pi
        log_pm = min(0.0, math.log(pm))
        t_stat_log = math.log(t_reg) if t_reg > 0.0 else None
        t_stat_val: float | None = t_reg
    else:
        log_terms = np.log(w[small]) - math.log(math.pi) - logp[small]
        log_big = logsumexp(log_terms)
        # Since p <= p_max < 1, t_reg is bounded and |t_reg| * exp(-log_big) << 1
        rel_shift = t_reg * math.exp(-log_big) if log_big < 700.0 else 0.0
        log_T = log_big + math.log1p(rel_shift)
        # Relative error of 1/(pi * T) vs atan2(1, T)/pi is ~ 1/(3*T^2) < 1e-30
        log_pm = min(0.0, -math.log(math.pi) - log_T)
        t_stat_log = log_T
        t_stat_val = math.exp(log_T) if log_T < 700.0 else None

    flags: list[Flag] = []
    if n_capped > 0:
        flags.append(Flag(FlagCode.HIGH_P_CAPPED, {"n_capped": n_capped, "p_max": p_max}))

    entry = acat.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=AcatOut(
            pvalue=PValue(log_pm, tail=Tail.OMNIBUS),
            t_stat_log=t_stat_log,
            t_stat=t_stat_val,
            n_inputs=len(pvalues),
            n_capped_high=n_capped,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.acat.acat",
            params={"p_max": p_max, "n_inputs": len(pvalues)},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/acat@1",
    )

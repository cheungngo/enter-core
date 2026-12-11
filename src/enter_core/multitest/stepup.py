"""Log-space BH, BY, Bonferroni, and Holm multiple-testing adjustments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue
from enter_core.types.result import Provenance, Result


class AdjustMethod(str, Enum):
    BH = "BH"
    BY = "BY"
    BONFERRONI = "BONFERRONI"
    HOLM = "HOLM"


@dataclass(frozen=True, slots=True)
class MultiTestOut:
    adjusted: tuple[PValue, ...]
    rejected: tuple[bool, ...]
    alpha: float
    method: AdjustMethod
    n_rejected: int


@claim("MULTITEST.STEPUP")
def adjust_pvalues(
    pvalues: Sequence[PValue],
    *,
    method: AdjustMethod = AdjustMethod.BH,
    alpha: float = 0.05,
) -> Result[MultiTestOut]:
    """Adjust PValues directly in log-space for BH, BY, Bonferroni, or Holm."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    m = len(pvalues)
    if m == 0:
        raise ValueError("adjust_pvalues requires at least one PValue.")
    for pv in pvalues:
        if not isinstance(pv, PValue):
            raise TypeError(f"Expected PValue, got {type(pv).__name__}")

    logp = np.array([pv.logp for pv in pvalues], dtype=float)
    log_alpha = math.log(alpha)

    if method is AdjustMethod.BONFERRONI:
        adj_logp = np.minimum(0.0, logp + math.log(m))
    elif method is AdjustMethod.HOLM:
        order = np.argsort(logp)
        sorted_lp = logp[order]
        mult = np.log(np.arange(m, 0, -1, dtype=float))
        step_lp = np.minimum(0.0, sorted_lp + mult)
        # Step-down monotone cummax
        step_lp = np.maximum.accumulate(step_lp)
        adj_logp = np.empty(m, dtype=float)
        adj_logp[order] = step_lp
    elif method in (AdjustMethod.BH, AdjustMethod.BY):
        c_m = 1.0 if method is AdjustMethod.BH else float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
        order = np.argsort(logp)
        sorted_lp = logp[order]
        ranks = np.arange(1, m + 1, dtype=float)
        raw_adj = sorted_lp + math.log(m) + math.log(c_m) - np.log(ranks)
        # Step-up monotone cummin from right to left
        monotone = np.minimum.accumulate(raw_adj[::-1])[::-1]
        monotone = np.minimum(0.0, monotone)
        adj_logp = np.empty(m, dtype=float)
        adj_logp[order] = monotone
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    adjusted = tuple(PValue(float(lp), tail=pvalues[i].tail) for i, lp in enumerate(adj_logp))
    rejected = tuple(bool(lp <= log_alpha + 1e-15) for lp in adj_logp)
    entry = adjust_pvalues.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=MultiTestOut(
            adjusted=adjusted,
            rejected=rejected,
            alpha=alpha,
            method=method,
            n_rejected=sum(rejected),
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.multitest.stepup.adjust_pvalues",
            params={"method": method.value, "alpha": alpha, "m": m},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/multitest@1",
    )

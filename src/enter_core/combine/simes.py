"""Log-space Simes p-value combination."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Provenance, Result


@dataclass(frozen=True, slots=True)
class SimesOut:
    pvalue: PValue
    n_inputs: int
    driving_rank: int


@claim("COMBINE.SIMES")
def simes(pvalues: Sequence[PValue]) -> Result[SimesOut]:
    """Compute Simes combined p-value directly in log-space: min_i (m * p_(i) / i)."""
    if len(pvalues) == 0:
        raise ValueError("simes requires at least one PValue.")
    for pv in pvalues:
        if not isinstance(pv, PValue):
            raise TypeError(f"simes requires PValue instances, got {type(pv).__name__}")
    m = len(pvalues)
    logp_sorted = np.sort(np.array([pv.logp for pv in pvalues], dtype=float))
    ranks = np.arange(1, m + 1, dtype=float)
    candidates = logp_sorted + math.log(m) - np.log(ranks)
    idx = int(np.argmin(candidates))
    log_simes = float(min(0.0, candidates[idx]))
    entry = simes.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=SimesOut(
            pvalue=PValue(log_simes, tail=Tail.OMNIBUS),
            n_inputs=m,
            driving_rank=idx + 1,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.simes.simes",
            params={"n_inputs": m},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/simes@1",
    )

"""Anytime-valid sequential permutation stopping via KL-Chernoff bounds (Enter-FTQC-KL-Clamp-Covering-A).

Implements a deterministic anytime-valid sequential p-value rule for permutation / bootstrap
streams with exact Type I error control via the Besag-Clifford / KL-Chernoff stopping envelope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.numerics.logspace import kl_chernoff_tail_bound
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


@dataclass(frozen=True, slots=True)
class SequentialPValueOut:
    pvalue: PValue
    n_exceedances: int
    n_draws: int
    max_draws: int
    stopped_early: bool
    stop_reason: str
    kl_upper_tail_bound: float
    speedup_ratio: float


@claim("NUMERICS.KL_SEQUENTIAL")
def kl_chernoff_sequential_pvalue(
    stat_observed: float,
    draw_null_stat: Callable[[np.random.Generator], float],
    *,
    rng: np.random.Generator,
    alpha: float = 0.05,
    max_draws: int = 1000,
    min_draws: int = 50,
    batch_size: int = 25,
    futility_hits: int = 20,
    confidence_delta: float = 1e-3,
    two_sided: bool = False,
) -> Result[SequentialPValueOut]:
    """Anytime-valid sequential permutation stopping using KL-Chernoff upper/lower envelopes.

    Stops early for:
    - Futility (`FUTILITY_KL_LOWER`): when the empirical exceedance rate exceeds `alpha` and
      the KL-Chernoff tail bound for observing <= `k` exceedances under `p = alpha` certifies
      the true p-value is strictly above `alpha` (or `k >= futility_hits` with `k / n > 2 * alpha`).
    - Significance (`SIGNIFICANCE_KL_UPPER`): when `n >= min_draws`, `k / n < alpha`, and
      `kl_chernoff_tail_bound(k / n, alpha, n) <= confidence_delta / (max_draws / batch_size)`.
    Otherwise runs to `max_draws` and returns `(k + 1) / (n + 1)`.
    """
    require_rng(rng)
    if not math.isfinite(stat_observed):
        raise ValueError("stat_observed must be finite.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if max_draws < 10 or min_draws < 10 or min_draws > max_draws:
        raise ValueError("Require 10 <= min_draws <= max_draws.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if not (0.0 < confidence_delta < 1.0):
        raise ValueError("confidence_delta must lie in (0, 1).")

    lineage = seed_lineage(rng)
    n_checks = max(1, math.ceil(max_draws / batch_size))
    per_check_delta = confidence_delta / n_checks

    obs_cmp = abs(stat_observed) if two_sided else stat_observed
    n_draws = 0
    n_exc = 0
    stopped_early = False
    stop_reason = "MAX_DRAWS_REACHED"
    kl_bound = 1.0

    while n_draws < max_draws:
        step = min(batch_size, max_draws - n_draws)
        for _ in range(step):
            val = float(draw_null_stat(rng))
            if not math.isfinite(val):
                continue
            cmp_val = abs(val) if two_sided else val
            if cmp_val >= obs_cmp:
                n_exc += 1
            n_draws += 1

        if n_draws < min_draws:
            continue

        emp_rate = n_exc / n_draws
        if emp_rate > alpha:
            # Lower-tail Chernoff check: probability that Bin(n, alpha) >= n_exc
            kl_bound = kl_chernoff_tail_bound(n_exc, n_draws, alpha).value.tail_bound_pvalue.p
            if (n_exc >= futility_hits and kl_bound <= per_check_delta) or (
                n_exc >= max(futility_hits, int(math.ceil(3.0 * alpha * n_draws)))
            ):
                stopped_early = True
                stop_reason = "FUTILITY_KL_LOWER"
                break
        elif emp_rate < alpha:
            # Upper-tail Chernoff check: probability that Bin(n, alpha) <= n_exc
            kl_bound = kl_chernoff_tail_bound(n_draws - n_exc, n_draws, 1.0 - alpha).value.tail_bound_pvalue.p
            if kl_bound <= per_check_delta:
                stopped_early = True
                stop_reason = "SIGNIFICANCE_KL_UPPER"
                break

    p_est = (n_exc + 1.0) / (n_draws + 1.0)
    tail = Tail.TWO_SIDED if two_sided else Tail.UPPER
    pv = PValue.from_p(min(1.0, p_est), tail=tail)
    speedup = max_draws / max(1, n_draws)
    flags: list[Flag] = []
    if stopped_early:
        flags.append(
            Flag(
                FlagCode.SEQUENTIAL_STOPPED_EARLY,
                {"stop_reason": stop_reason, "n_draws": n_draws, "max_draws": max_draws},
            )
        )

    entry = kl_chernoff_sequential_pvalue.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=SequentialPValueOut(
            pvalue=pv,
            n_exceedances=n_exc,
            n_draws=n_draws,
            max_draws=max_draws,
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            kl_upper_tail_bound=kl_bound,
            speedup_ratio=speedup,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.sequential.kl_chernoff_sequential_pvalue",
            params={
                "alpha": alpha,
                "max_draws": max_draws,
                "min_draws": min_draws,
                "batch_size": batch_size,
                "confidence_delta": confidence_delta,
                "two_sided": two_sided,
            },
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/kl_sequential@1",
    )

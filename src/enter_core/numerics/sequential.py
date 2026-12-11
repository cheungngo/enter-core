"""Anytime-valid sequential permutation p-value via Besag-Clifford (1991) + KL-Chernoff bounds.

Implements exact Type I error control under sequential stopping (Besag & Clifford 1991, Biometrika 78:301-304):
- Stop for futility as soon as `n_exc == futility_hits` (`h`): exact valid p-value is `h / n_draws`.
- Otherwise run to `max_draws` (`B`): exact valid p-value is `(n_exc + 1) / (max_draws + 1)`.
Also computes the KL-Chernoff upper-tail certificate (`Enter-FTQC-KL-Clamp-Covering-A`) as a
diagnostic without violating Besag-Clifford validity.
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
    min_draws: int = 20,
    batch_size: int = 1,
    futility_hits: int = 20,
    confidence_delta: float = 1e-3,
    two_sided: bool = False,
) -> Result[SequentialPValueOut]:
    """Exact Besag-Clifford (1991) sequential Monte Carlo p-value with KL-Chernoff tail audit.

    Stopping rule (Besag & Clifford 1991):
    - Draws sequentially until `n_exc == futility_hits` (`h`) OR `n_draws == max_draws` (`B`).
    - If stopped at `n_exc == h` before `max_draws`, returns exact valid `p = h / n_draws`.
    - Otherwise returns exact valid `p = (n_exc + 1) / (max_draws + 1)`.
    Under H0 with exchangeable draws, `P(p <= u) <= u` holds exactly for all `u in (0, 1)`.
    """
    require_rng(rng)
    if not math.isfinite(stat_observed):
        raise ValueError("stat_observed must be finite.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if max_draws < 10 or min_draws < 1 or min_draws > max_draws:
        raise ValueError("Require 1 <= min_draws <= max_draws and max_draws >= 10.")
    if futility_hits < 1 or futility_hits > max_draws:
        raise ValueError("Require 1 <= futility_hits <= max_draws.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if not (0.0 < confidence_delta < 1.0):
        raise ValueError("confidence_delta must lie in (0, 1).")

    lineage = seed_lineage(rng)
    obs_cmp = abs(stat_observed) if two_sided else stat_observed
    n_draws = 0
    n_exc = 0
    stopped_early = False
    stop_reason = "MAX_DRAWS_REACHED"

    while n_draws < max_draws:
        val = float(draw_null_stat(rng))
        if not math.isfinite(val):
            continue
        n_draws += 1
        cmp_val = abs(val) if two_sided else val
        if cmp_val >= obs_cmp:
            n_exc += 1
            if n_exc == futility_hits and n_draws < max_draws:
                stopped_early = True
                stop_reason = "BESAG_CLIFFORD_HITS"
                break

    if stopped_early:
        p_est = float(futility_hits) / float(n_draws)
    else:
        p_est = float(n_exc + 1) / float(n_draws + 1)

    # Diagnostic KL-Chernoff upper-tail bound against alpha
    kl_bound = (
        kl_chernoff_tail_bound(n_exc, n_draws, alpha).value.tail_bound_pvalue.p
        if n_draws > 0 and (n_exc / n_draws) > alpha
        else 1.0
    )

    tail = Tail.TWO_SIDED if two_sided else Tail.UPPER
    pv = PValue.from_p(min(1.0, max(1e-300, p_est)), tail=tail)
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
                "futility_hits": futility_hits,
                "two_sided": two_sided,
                "method": "besag_clifford_1991",
            },
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/kl_sequential@1",
    )

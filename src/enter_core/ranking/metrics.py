"""Ranking stability metrics: Kendall tau-b (with tie count), finite-depth & extrapolated RBO, Jaccard, sweep."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau

from enter_core.claims.decorators import claim
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.result import Provenance, Result


@dataclass(frozen=True, slots=True)
class RankStabilityOut:
    kendall_tau_b: Lifted[float]
    n_ties_a: int
    n_ties_b: int
    rbo_truncated: Lifted[float]
    rbo_extrapolated: Lifted[float]
    jaccard: Lifted[float]
    rbo_p: float
    tie_breaking: str


def _count_ties(seq: Sequence[float]) -> int:
    arr = np.asarray(seq, dtype=float)
    _, counts = np.unique(arr, return_counts=True)
    return int(np.sum(counts[counts > 1] - 1))


def _finite_and_extrapolated_rbo(
    list_a: Sequence[str], list_b: Sequence[str], *, p: float = 0.85
) -> tuple[Lifted[float], Lifted[float]]:
    if not (0.0 < p < 1.0):
        raise ValueError(f"RBO persistence p must lie in (0, 1), got {p}")
    if len(list_a) != len(set(list_a)) or len(list_b) != len(set(list_b)):
        raise ValueError("RBO requires unique items within each ranked list.")
    k = min(len(list_a), len(list_b))
    if k == 0:
        m = Lifted.missing(MissingReason.INVALID_INPUT)
        return m, m
    seen_a: set[str] = set()
    seen_b: set[str] = set()
    sum_term = 0.0
    a_d = 0.0
    for d in range(1, k + 1):
        seen_a.add(list_a[d - 1])
        seen_b.add(list_b[d - 1])
        overlap = len(seen_a & seen_b)
        a_d = overlap / d
        sum_term += (p ** (d - 1)) * a_d
    rbo_trunc = (1.0 - p) * sum_term
    rbo_ext = rbo_trunc + (p ** k) * a_d
    return Lifted.of(rbo_trunc), Lifted.of(rbo_ext)


@claim("RANKING.METRICS")
def rank_stability(
    ranked_a: Sequence[str],
    ranked_b: Sequence[str],
    *,
    scores_a: Mapping[str, float] | None = None,
    scores_b: Mapping[str, float] | None = None,
    rbo_p: float = 0.85,
    tie_breaking: str = "average",
) -> Result[RankStabilityOut]:
    """Compute Kendall tau-b (with tie counts), truncated & extrapolated RBO, and Jaccard."""
    rbo_tr, rbo_ex = _finite_and_extrapolated_rbo(ranked_a, ranked_b, p=rbo_p)
    set_a, set_b = set(ranked_a), set(ranked_b)
    union_sz = len(set_a | set_b)
    jac = Lifted.of(len(set_a & set_b) / union_sz) if union_sz > 0 else Lifted.missing(MissingReason.INVALID_INPUT)

    common = sorted(set_a & set_b)
    if len(common) >= 2:
        if scores_a is not None and scores_b is not None:
            va = [float(scores_a[g]) for g in common]
            vb = [float(scores_b[g]) for g in common]
        else:
            pos_a = {item: idx for idx, item in enumerate(ranked_a)}
            pos_b = {item: idx for idx, item in enumerate(ranked_b)}
            va = [float(pos_a[g]) for g in common]
            vb = [float(pos_b[g]) for g in common]
        n_ties_a = _count_ties(va)
        n_ties_b = _count_ties(vb)
        kt = kendalltau(va, vb, variant="b")
        tau_val = Lifted.of(float(kt.statistic)) if np.isfinite(kt.statistic) else Lifted.missing(MissingReason.NON_FINITE)
    else:
        n_ties_a = 0
        n_ties_b = 0
        tau_val = Lifted.missing(MissingReason.UNDERPOWERED)

    entry = rank_stability.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=RankStabilityOut(
            kendall_tau_b=tau_val,
            n_ties_a=n_ties_a,
            n_ties_b=n_ties_b,
            rbo_truncated=rbo_tr,
            rbo_extrapolated=rbo_ex,
            jaccard=jac,
            rbo_p=rbo_p,
            tie_breaking=tie_breaking,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.ranking.metrics.rank_stability",
            params={"rbo_p": rbo_p, "tie_breaking": tie_breaking},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/ranking@1",
    )


def cutoff_sweep(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    cutoffs: Sequence[int],
    *,
    rbo_p: float = 0.85,
    tie_breaking: str = "lexicographic_id",
) -> dict[int, Result[RankStabilityOut]]:
    """Evaluate ranking stability across a sequence of top-k cutoffs with deterministic tie-breaking."""
    order_a = [k for k, _ in sorted(scores_a.items(), key=lambda kv: (-kv[1], kv[0]))]
    order_b = [k for k, _ in sorted(scores_b.items(), key=lambda kv: (-kv[1], kv[0]))]
    out: dict[int, Result[RankStabilityOut]] = {}
    for k in cutoffs:
        if k <= 0:
            raise ValueError(f"Cutoff k must be positive, got {k}")
        out[int(k)] = rank_stability(
            order_a[:k],
            order_b[:k],
            scores_a=scores_a,
            scores_b=scores_b,
            rbo_p=rbo_p,
            tie_breaking=tie_breaking,
        )
    return out

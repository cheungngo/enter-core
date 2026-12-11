"""Besag-Clifford parallel MCMC degree-preserving network rewiring null (Oai219)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage, spawn_rngs


@dataclass(frozen=True, slots=True)
class RewiringOut:
    observed_score: float
    null_scores: np.ndarray
    pvalue_upper: PValue
    pvalue_lower: PValue
    acceptance_rate: float
    effective_sample_size: float
    n_draws: int
    k_steps: int


def _canonical_edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _mcmc_double_edge_swap(
    edges: list[tuple[int, int]],
    n_steps: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int]], int]:
    """Perform n_steps double-edge swaps preserving node degrees and simple-graph structure."""
    edge_set = set(edges)
    edge_list = list(edges)
    m = len(edge_list)
    accepted = 0
    if m < 2:
        return sorted(edge_list), 0

    for _ in range(n_steps):
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m - 1))
        if j >= i:
            j += 1
        u, v = edge_list[i]
        x, y = edge_list[j]
        if rng.random() < 0.5:
            x, y = y, x
        if u == x or v == y or u == y or v == x:
            continue
        e1 = _canonical_edge(u, x)
        e2 = _canonical_edge(v, y)
        if e1 == e2 or e1 in edge_set or e2 in edge_set:
            continue
        edge_set.remove(edge_list[i])
        edge_set.remove(edge_list[j])
        edge_set.add(e1)
        edge_set.add(e2)
        edge_list[i] = e1
        edge_list[j] = e2
        accepted += 1
    return sorted(edge_list), accepted


@claim("NETWORK.REWIRING")
def besag_clifford_rewiring_null(
    edges: Sequence[tuple[int, int]],
    score_fn: Callable[[list[tuple[int, int]]], float],
    *,
    rng: np.random.Generator,
    n_draws: int = 100,
    k_steps: int | None = None,
) -> Result[RewiringOut]:
    """Besag-Clifford (1989) parallel MCMC rewiring null.

    Runs k steps backwards from the observed graph to a hub, then spawns n_draws
    independent forward chains of length k. Edges are passed to score_fn in sorted order.
    """
    require_rng(rng)
    if n_draws < 2:
        raise ValueError("n_draws must be >= 2.")
    clean_edges = sorted({_canonical_edge(int(u), int(v)) for u, v in edges if int(u) != int(v)})
    m = len(clean_edges)
    if m < 2:
        raise ValueError("Graph must have at least 2 simple edges.")
    steps = k_steps if k_steps is not None else max(10, 2 * m)

    lineage = seed_lineage(rng)
    obs_score = float(score_fn(clean_edges))

    # Backward chain to hub
    hub_edges, acc_back = _mcmc_double_edge_swap(clean_edges, steps, rng)
    total_proposed = steps
    total_accepted = acc_back

    # Parallel independent forward chains from hub
    child_rngs = spawn_rngs(rng, n_draws)
    null_scores = np.empty(n_draws, dtype=float)
    for idx, crng in enumerate(child_rngs):
        fwd_edges, acc = _mcmc_double_edge_swap(hub_edges, steps, crng)
        total_proposed += steps
        total_accepted += acc
        null_scores[idx] = float(score_fn(fwd_edges))

    acc_rate = total_accepted / float(max(total_proposed, 1))
    # ESS estimate from unique score diversity / variance stability
    sd = float(np.std(null_scores, ddof=1))
    if sd <= 1e-15:
        ess = 1.0
    else:
        # Lag-1 autocorrelation across draws
        centered = null_scores - float(np.mean(null_scores))
        r1 = float(np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered))
        r1 = max(-0.99, min(0.99, r1))
        ess = float(n_draws * (1.0 - r1) / (1.0 + r1)) if r1 > 0.0 else float(n_draws)

    p_up = (int(np.sum(null_scores >= obs_score)) + 1.0) / (n_draws + 1.0)
    p_lo = (int(np.sum(null_scores <= obs_score)) + 1.0) / (n_draws + 1.0)
    flags: list[Flag] = []
    if acc_rate < 0.05:
        flags.append(Flag(FlagCode.LOW_REWIRE_ACCEPTANCE, {"acceptance_rate": acc_rate}))

    entry = besag_clifford_rewiring_null.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=RewiringOut(
            observed_score=obs_score,
            null_scores=null_scores,
            pvalue_upper=PValue.from_p(p_up, tail=Tail.UPPER),
            pvalue_lower=PValue.from_p(p_lo, tail=Tail.LOWER),
            acceptance_rate=acc_rate,
            effective_sample_size=ess,
            n_draws=n_draws,
            k_steps=steps,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.network.rewiring.besag_clifford_rewiring_null",
            params={"n_draws": n_draws, "k_steps": steps, "n_edges": m},
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/rewiring@1",
    )

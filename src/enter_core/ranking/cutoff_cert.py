"""Top-k ranking cutoff stability certificate (X-Cutoff-B / X-Spec-A/ST)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class CutoffCertOut:
    top_k: int
    n_items: int
    kth_score: float
    k_plus_1_score: float
    boundary_gap: float
    perturbation_radius: float
    certified_stable: bool
    safety_margin: float
    has_tie_at_boundary: bool = False


@claim("RANKING.CUTOFF_CERT")
def cutoff_stability_certificate(
    scores: Sequence[float] | np.ndarray,
    *,
    top_k: int,
    perturbation_radius: float,
    higher_is_better: bool = True,
) -> Result[CutoffCertOut]:
    """Certify top-k ranking stability under bounded L-infinity score perturbation (X-Cutoff-B).

    Under any additive perturbation |delta_i| <= perturbation_radius, the top-k set is
    guaranteed invariant iff the boundary gap |s_(k) - s_(k+1)| > 2 * perturbation_radius.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("scores must be a finite 1D sequence of length >= 2.")
    if not (1 <= top_k < arr.size):
        raise ValueError(f"top_k must satisfy 1 <= top_k < len(scores), got {top_k}")
    if perturbation_radius < 0.0 or not np.isfinite(perturbation_radius):
        raise ValueError("perturbation_radius must be finite and >= 0.")

    ordered = np.sort(arr)[::-1] if higher_is_better else np.sort(arr)
    s_k = float(ordered[top_k - 1])
    s_k1 = float(ordered[top_k])
    gap = abs(s_k - s_k1)
    has_tie = gap <= 1e-15
    margin = gap - 2.0 * perturbation_radius
    stable = (not has_tie) and (margin > 0.0)

    flags: list[Flag] = []
    if not stable:
        flags.append(
            Flag(
                FlagCode.CUTOFF_UNSTABLE,
                {
                    "top_k": top_k,
                    "boundary_gap": gap,
                    "perturbation_radius": perturbation_radius,
                    "safety_margin": margin,
                },
            )
        )

    entry = cutoff_stability_certificate.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=CutoffCertOut(
            top_k=top_k,
            n_items=int(arr.size),
            kth_score=s_k,
            k_plus_1_score=s_k1,
            boundary_gap=gap,
            perturbation_radius=perturbation_radius,
            certified_stable=stable,
            safety_margin=margin,
            has_tie_at_boundary=has_tie,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.ranking.cutoff_cert.cutoff_stability_certificate",
            params={
                "top_k": top_k,
                "perturbation_radius": perturbation_radius,
                "higher_is_better": higher_is_better,
            },
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/cutoff_cert@1",
    )

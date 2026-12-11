"""Within-locus Weighted Power Mean (WPM) sensitivity audit (shared from cgr_enter)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, Provenance, Result


@dataclass(frozen=True, slots=True)
class WPMAuditOut:
    n_loci: int
    p_grid: tuple[float, ...]
    scores_by_p: dict[float, float]
    max_abs_shift: float
    monotone_in_p: bool
    sign_concordant: bool


@claim("META.WPM_AUDIT")
def wpm_locus_sensitivity_audit(
    locus_values: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    p_grid: Sequence[float] = (-1.0, 0.0, 1.0, 2.0),
) -> Result[WPMAuditOut]:
    """Evaluate sensitivity of positive locus magnitudes across weighted power means M_p.

    Checks Jensen monotonicity (M_p non-decreasing in p for positive inputs) and quantifies
    maximum shift across the power grid p_grid (harmonic p=-1, geometric p=0, arithmetic p=1,
    quadratic p=2).
    """
    vals = np.asarray(locus_values, dtype=float)
    if vals.ndim != 1 or vals.size == 0 or not np.all(np.isfinite(vals)):
        raise ValueError("locus_values must be a non-empty finite 1D sequence.")
    m = vals.size
    w = np.ones(m, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (m,) or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, positive-sum matching locus_values.")
    w_norm = w / float(np.sum(w))

    sign_concordant = bool(np.all(vals > 0.0) or np.all(vals < 0.0))
    abs_vals = np.maximum(np.abs(vals), 1e-15)
    p_sorted = tuple(sorted(float(p) for p in p_grid))
    scores: dict[float, float] = {}
    for p in p_sorted:
        if abs(p) < 1e-12:
            mp = float(math.exp(float(np.sum(w_norm * np.log(abs_vals)))))
        else:
            mp = float(float(np.sum(w_norm * (abs_vals ** p))) ** (1.0 / p))
        scores[p] = mp

    ordered = [scores[p] for p in p_sorted]
    monotone = all(ordered[i] <= ordered[i + 1] + 1e-12 for i in range(len(ordered) - 1))
    max_shift = max(ordered) - min(ordered) if ordered else 0.0

    entry = wpm_locus_sensitivity_audit.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=WPMAuditOut(
            n_loci=m,
            p_grid=p_sorted,
            scores_by_p=scores,
            max_abs_shift=max_shift,
            monotone_in_p=monotone,
            sign_concordant=sign_concordant,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.wpm.wpm_locus_sensitivity_audit",
            params={"n_loci": m, "p_grid": list(p_sorted)},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/wpm_audit@1",
    )

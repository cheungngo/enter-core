"""Relative sign-cancellation audit across multi-stage cascades (P2-Rel-Cancel-ST / P2-Intertwiner-A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class RelativeCancelOut:
    net_sum: float
    l1_sum: float
    cancellation_ratio: Lifted[float]
    n_positive: int
    n_negative: int
    cancellation_flagged: bool


@claim("META.RELATIVE_CANCEL")
def relative_sign_cancellation_audit(
    effects: Sequence[float] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    cancellation_threshold: float = 0.50,
) -> Result[RelativeCancelOut]:
    """Detect destructive sign cancellation across opposing molecular or tissue pathways.

    Computes cancellation_ratio = 1 - |sum(w_i * e_i)| / sum(w_i * |e_i|) in [0, 1].
    A ratio of 0 indicates complete sign concordance; a ratio approaching 1 indicates near-total
    destructive interference (e.g., opposing neuronal vs. glial effects cancelling in bulk tissue).
    """
    e = np.asarray(effects, dtype=float)
    if e.ndim != 1 or e.size == 0 or not np.all(np.isfinite(e)):
        raise ValueError("effects must be a non-empty finite 1D sequence.")
    if not (0.0 < cancellation_threshold <= 1.0):
        raise ValueError("cancellation_threshold must lie in (0, 1].")
    m = e.size
    w = np.ones(m, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (m,) or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("weights must be finite, non-negative, positive-sum matching effects.")

    net_sum = float(np.sum(w * e))
    l1_sum = float(np.sum(w * np.abs(e)))
    if l1_sum == 0.0:
        ratio_lv: Lifted[float] = Lifted.missing(MissingReason.DIVISION_BY_ZERO)
    else:
        ratio_lv = Lifted.of(max(0.0, min(1.0, float(1.0 - abs(net_sum) / l1_sum))))
    n_pos = int(np.sum(e > 0.0))
    n_neg = int(np.sum(e < 0.0))
    flagged = (not ratio_lv.is_missing) and (ratio_lv.unwrap() >= cancellation_threshold) and (n_pos > 0) and (n_neg > 0)

    flags: list[Flag] = []
    if flagged:
        flags.append(
            Flag(
                FlagCode.SIGN_CANCELLATION_DETECTED,
                {"cancellation_ratio": (None if ratio_lv.is_missing else ratio_lv.unwrap()), "n_positive": n_pos, "n_negative": n_neg},
            )
        )

    entry = relative_sign_cancellation_audit.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=RelativeCancelOut(
            net_sum=net_sum,
            l1_sum=l1_sum,
            cancellation_ratio=ratio_lv,
            n_positive=n_pos,
            n_negative=n_neg,
            cancellation_flagged=flagged,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.cascade.relative_sign_cancellation_audit",
            params={"n_effects": m, "cancellation_threshold": cancellation_threshold},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/relative_cancel@1",
    )

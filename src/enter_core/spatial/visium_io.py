"""Long-format spatialLIBD / Visium laminar pivot utilities for donor-clustered CR2."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

SUPERFICIAL_LAYERS: frozenset[str] = frozenset({"LAYER1", "LAYER2", "LAYER3", "L1", "L2", "L3", "L2/3"})
DEEP_LAYERS: frozenset[str] = frozenset({"LAYER4", "LAYER5", "LAYER6", "L4", "L5", "L6", "L5/6"})


@dataclass(frozen=True)
class VisiumPivotOut:
    """Donor-level superficial vs. deep laminar contrast table ready for CR2 inference."""

    donors: tuple[str, ...]
    delta_lam: np.ndarray
    superficial_mean: np.ndarray
    deep_mean: np.ndarray
    n_donors: int
    n_rows_used: int


def pivot_spatiallibd_long_to_donor_contrast(
    rows: Sequence[Mapping[str, Any]],
    *,
    donor_keys: Sequence[str] = ("BrNum", "donor_id", "donor", "sample_id", "subject_id"),
    layer_keys: Sequence[str] = ("spatialLIBD", "layer", "layer_guess", "layer_guess_reordered"),
    score_keys: Sequence[str] = ("score", "value", "expr", "z_score", "delta_lam", "expression"),
) -> VisiumPivotOut:
    """Pivot long-format spatialLIBD records into donor-level superficial - deep contrast."""
    sup_by_donor: dict[str, list[float]] = defaultdict(list)
    deep_by_donor: dict[str, list[float]] = defaultdict(list)
    used = 0

    for row in rows:
        donor = ""
        for dk in donor_keys:
            if dk in row and row[dk] is not None and str(row[dk]).strip():
                donor = str(row[dk]).strip()
                break
        if not donor:
            continue

        layer_raw = ""
        for lk in layer_keys:
            if lk in row and row[lk] is not None and str(row[lk]).strip():
                layer_raw = str(row[lk]).strip().upper().replace(" ", "")
                break
        if not layer_raw:
            continue

        score_val = float("nan")
        for sk in score_keys:
            if sk in row and row[sk] is not None:
                try:
                    score_val = float(row[sk])
                    break
                except (TypeError, ValueError):
                    pass
        if not math.isfinite(score_val):
            continue

        if layer_raw in SUPERFICIAL_LAYERS:
            sup_by_donor[donor].append(score_val)
            used += 1
        elif layer_raw in DEEP_LAYERS:
            deep_by_donor[donor].append(score_val)
            used += 1

    common_donors = sorted(set(sup_by_donor.keys()) & set(deep_by_donor.keys()))
    sup_means = np.array([float(np.mean(sup_by_donor[d])) for d in common_donors], dtype=np.float64)
    deep_means = np.array([float(np.mean(deep_by_donor[d])) for d in common_donors], dtype=np.float64)
    delta = sup_means - deep_means
    return VisiumPivotOut(
        donors=tuple(common_donors),
        delta_lam=delta,
        superficial_mean=sup_means,
        deep_mean=deep_means,
        n_donors=len(common_donors),
        n_rows_used=used,
    )

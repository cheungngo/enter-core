"""Deattenuated cross-ancestry genetic correlation with block-jackknife CI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.result import Provenance, Result


@dataclass(frozen=True, slots=True)
class DeattenuatedRgOut:
    rg: Lifted[float]
    se_jackknife: Lifted[float]
    ci_95: tuple[float, float] | None
    n_blocks: int


def _deattenuated_point(ba: np.ndarray, sa: np.ndarray, bb: np.ndarray, sb: np.ndarray) -> float | None:
    va = float(np.var(ba, ddof=1) - np.mean(sa ** 2))
    vb = float(np.var(bb, ddof=1) - np.mean(sb ** 2))
    if va <= 0.0 or vb <= 0.0:
        return None
    cov_ab = float(np.cov(ba, bb, ddof=1)[0, 1])
    return max(-1.0, min(1.0, cov_ab / math.sqrt(va * vb)))


@claim("CROSS_ANCESTRY.RG")
def deattenuated_rg(
    beta_a: np.ndarray,
    se_a: np.ndarray,
    beta_b: np.ndarray,
    se_b: np.ndarray,
    *,
    blocks: Sequence[int] | np.ndarray,
) -> Result[DeattenuatedRgOut]:
    """Estimate deattenuated genetic correlation with delete-one-block jackknife SE and 95% CI."""
    ba = np.asarray(beta_a, dtype=float)
    sa = np.asarray(se_a, dtype=float)
    bb = np.asarray(beta_b, dtype=float)
    sb = np.asarray(se_b, dtype=float)
    blk = np.asarray(blocks)
    if not (ba.shape == sa.shape == bb.shape == sb.shape == blk.shape) or ba.ndim != 1:
        raise ValueError("All inputs must be 1D arrays of identical length.")
    unique_b = np.unique(blk)
    n_b = len(unique_b)
    if n_b < 2:
        raise ValueError("At least 2 blocks are required for block jackknife.")

    pt = _deattenuated_point(ba, sa, bb, sb)
    entry = deattenuated_rg.__enter_claim__  # type: ignore[attr-defined]
    if pt is None:
        m = Lifted.missing(MissingReason.UNDERPOWERED)
        return Result(
            value=DeattenuatedRgOut(rg=m, se_jackknife=m, ci_95=None, n_blocks=n_b),
            flags=(),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.cross_ancestry.rg.deattenuated_rg",
                params={"n_blocks": n_b},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/cross_ancestry@1",
        )

    jk_vals: list[float] = []
    for b in unique_b:
        keep = blk != b
        val = _deattenuated_point(ba[keep], sa[keep], bb[keep], sb[keep])
        if val is not None:
            jk_vals.append(val)

    if len(jk_vals) < 2:
        se_jk = Lifted.missing(MissingReason.UNDERPOWERED)
        ci = None
    else:
        arr = np.asarray(jk_vals, dtype=float)
        m_jk = len(arr)
        mean_jk = float(np.mean(arr))
        se_v = math.sqrt(((m_jk - 1.0) / m_jk) * float(np.sum((arr - mean_jk) ** 2)))
        se_jk = Lifted.of(se_v)
        ci = (max(-1.0, pt - 1.959963984540054 * se_v), min(1.0, pt + 1.959963984540054 * se_v))

    return Result(
        value=DeattenuatedRgOut(rg=Lifted.of(pt), se_jackknife=se_jk, ci_95=ci, n_blocks=n_b),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.cross_ancestry.rg.deattenuated_rg",
            params={"n_blocks": n_b},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/cross_ancestry@1",
    )

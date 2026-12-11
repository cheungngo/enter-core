"""Effective number of independent tests (Li-Ji capped, Gao, Galwey)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


class MeffMethod(str, Enum):
    LI_JI = "LI_JI"
    GAO = "GAO"
    GALWEY = "GALWEY"


@dataclass(frozen=True, slots=True)
class MeffOut:
    m_eff: float
    m_total: int
    method: MeffMethod
    lambda_min: float


@claim("LD.MEFF")
def effective_num_tests(
    ld_matrix: np.ndarray,
    *,
    method: MeffMethod = MeffMethod.LI_JI,
    gao_variance_threshold: float = 0.995,
) -> Result[MeffOut]:
    """Compute effective number of independent tests M_eff, capped at m with indefinite-LD flag."""
    R = np.asarray(ld_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] == 0:
        raise ValueError("ld_matrix must be a non-empty square 2D array.")
    if not np.all(np.isfinite(R)):
        raise ValueError("ld_matrix contains non-finite values.")
    m = R.shape[0]
    R = 0.5 * (R + R.T)
    eigs = np.linalg.eigvalsh(R)
    lam_min = float(eigs[0])
    flags: list[Flag] = []
    if lam_min < -1e-8:
        flags.append(Flag(FlagCode.INDEFINITE_LD, {"lambda_min": lam_min}))

    eigs_pos = np.maximum(eigs, 0.0)
    if method is MeffMethod.LI_JI:
        # Li & Ji (2005): sum(I(lam >= 1) + (lam - floor(lam))), capped at m
        raw = float(np.sum((eigs_pos >= 1.0).astype(float) + (eigs_pos - np.floor(eigs_pos))))
        m_eff = min(float(m), max(1.0, raw))
    elif method is MeffMethod.GAO:
        desc = np.sort(eigs_pos)[::-1]
        total = float(np.sum(desc))
        if total <= 0.0:
            m_eff = 1.0
        else:
            cum = np.cumsum(desc) / total
            idx = int(np.searchsorted(cum, gao_variance_threshold))
            m_eff = float(min(m, idx + 1))
    elif method is MeffMethod.GALWEY:
        s_sqrt = float(np.sum(np.sqrt(eigs_pos)))
        s_lin = float(np.sum(eigs_pos))
        m_eff = min(float(m), max(1.0, (s_sqrt * s_sqrt) / s_lin)) if s_lin > 0.0 else 1.0
    else:
        raise ValueError(f"Unsupported MeffMethod: {method!r}")

    entry = effective_num_tests.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=MeffOut(m_eff=m_eff, m_total=m, method=method, lambda_min=lam_min),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.ld.meff.effective_num_tests",
            params={"method": method.value, "m": m},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/ld_meff@1",
    )

"""Isolated experimental diagnostics (ADR-005): TAP/SK jamming, Holevo capacity, CAT(0) curvature.

Every function here returns ExperimentalResult (NOT Result) and emits ExperimentalWarning.
Production gates refuse ExperimentalResult at both type and runtime levels.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import ExperimentalResult, ExperimentalWarning, Provenance


@dataclass(frozen=True, slots=True)
class TapJammingOut:
    effective_beta: float
    sk_jamming_ratio: float
    microscopic_jamming_index: float
    free_energy_pressure: float
    is_jammed_heuristic: bool


@claim("EXPERIMENTAL.TAP_JAMMING")
def glassy_ld_jamming_diagnostic(
    ld_matrix: np.ndarray,
    *,
    beta_temp: float = 1.0,
) -> ExperimentalResult[TapJammingOut]:
    """Descriptive TAP/SK spin-glass LD jamming summary (prop:tap, Oai222, Oai227/A, Oai234).

    Strictly descriptive; must NEVER gate any evidentiary promotion or fine-mapping decision.
    """
    warnings.warn(
        "glassy_ld_jamming_diagnostic is EXPERIMENTAL and must not gate decisions.",
        ExperimentalWarning,
        stacklevel=2,
    )
    R = np.asarray(ld_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] < 2:
        raise ValueError("ld_matrix must be square 2D with dimension >= 2.")
    R = 0.5 * (R + R.T)
    p = R.shape[0]
    off = R - np.diag(np.diag(R))
    j2 = float(np.sum(off ** 2)) / max(1, p)
    sk_ratio = beta_temp * math.sqrt(max(j2, 0.0))
    eigs = np.linalg.eigvalsh(R)
    lam_max = float(eigs[-1])
    micro_jam = lam_max / float(p)
    # Free-energy pressure heuristic (Oai234)
    pressure = 0.25 * (beta_temp ** 2) * j2
    entry = glassy_ld_jamming_diagnostic.__enter_claim__  # type: ignore[attr-defined]
    return ExperimentalResult(
        value=TapJammingOut(
            effective_beta=beta_temp,
            sk_jamming_ratio=sk_ratio,
            microscopic_jamming_index=micro_jam,
            free_energy_pressure=pressure,
            is_jammed_heuristic=sk_ratio > 1.0,
        ),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.experimental.diagnostics.glassy_ld_jamming_diagnostic",
            params={"beta_temp": beta_temp, "p": p},
            rubric=entry.to_rubric(),
        ),
        warning="EXPERIMENTAL: TAP/SK jamming is descriptive only; never use as a gate.",
    )


@dataclass(frozen=True, slots=True)
class HolevoOut:
    holevo_bits: float
    channel_noise: float


@claim("EXPERIMENTAL.HOLEVO_CAPACITY")
def holevo_coloc_capacity_diagnostic(
    pp_h4: float,
    *,
    channel_noise: float = 0.05,
) -> ExperimentalResult[HolevoOut]:
    """Descriptive one-use Holevo capacity summary (Oai276/A); never use as a gate."""
    warnings.warn(
        "holevo_coloc_capacity_diagnostic is EXPERIMENTAL and must not gate decisions.",
        ExperimentalWarning,
        stacklevel=2,
    )
    if not (0.0 <= pp_h4 <= 1.0) or not (0.0 <= channel_noise < 0.5):
        raise ValueError("pp_h4 must be in [0, 1] and channel_noise in [0, 0.5).")

    def _h2(x: float) -> float:
        if x <= 0.0 or x >= 1.0:
            return 0.0
        return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

    p_out = pp_h4 * (1.0 - channel_noise) + (1.0 - pp_h4) * channel_noise
    chi = max(0.0, _h2(p_out) - _h2(channel_noise))
    entry = holevo_coloc_capacity_diagnostic.__enter_claim__  # type: ignore[attr-defined]
    return ExperimentalResult(
        value=HolevoOut(holevo_bits=chi, channel_noise=channel_noise),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.experimental.diagnostics.holevo_coloc_capacity_diagnostic",
            params={"pp_h4": pp_h4, "channel_noise": channel_noise},
            rubric=entry.to_rubric(),
        ),
        warning="EXPERIMENTAL: Holevo diagnostic is descriptive only; never use as a gate.",
    )


@dataclass(frozen=True, slots=True)
class Cat0Out:
    orthant_distance: float
    euclidean_distance: float
    excess_contraction: float
    same_orthant: bool


def cat0_orthant_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Metric on origin-glued orthant cone (Enter-TWAS thm:cat0-cn)."""
    ua = np.asarray(u, dtype=float)
    va = np.asarray(v, dtype=float)
    if ua.shape != va.shape:
        raise ValueError("u and v must have identical shapes.")
    same = bool(np.all(ua * va >= -1e-12))
    if same:
        return float(np.linalg.norm(ua - va))
    return float(np.linalg.norm(ua) + np.linalg.norm(va))


@claim("EXPERIMENTAL.CAT0_CURVATURE")
def cat0_excess_contraction(
    u: np.ndarray,
    v: np.ndarray,
) -> ExperimentalResult[Cat0Out]:
    """Descriptive CAT(0) orthant-cone excess contraction diagnostic (Enter-TWAS thm:cat0-cn)."""
    warnings.warn(
        "cat0_excess_contraction is EXPERIMENTAL and must not gate decisions.",
        ExperimentalWarning,
        stacklevel=2,
    )
    ua = np.asarray(u, dtype=float)
    va = np.asarray(v, dtype=float)
    same = bool(np.all(ua * va >= -1e-12))
    d_euc = float(np.linalg.norm(ua - va))
    d_cat0 = cat0_orthant_distance(ua, va)
    excess = d_cat0 - d_euc
    entry = cat0_excess_contraction.__enter_claim__  # type: ignore[attr-defined]
    return ExperimentalResult(
        value=Cat0Out(
            orthant_distance=d_cat0,
            euclidean_distance=d_euc,
            excess_contraction=excess,
            same_orthant=same,
        ),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.experimental.diagnostics.cat0_excess_contraction",
            params={"dim": int(ua.size)},
            rubric=entry.to_rubric(),
        ),
        warning="EXPERIMENTAL: CAT(0) curvature is descriptive only; never use as a gate.",
    )

"""Colocalization power diagnostic (PP.H3 + PP.H4) with explicit priors."""

from __future__ import annotations

import math
from dataclasses import dataclass

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class ColocPriors:
    p1: float = 1e-4
    p2: float = 1e-4
    p12: float = 1e-5


@dataclass(frozen=True, slots=True)
class ColocPowerOut:
    pp_h3: float
    pp_h4: float
    pp_h3_plus_h4: float
    h4_given_h34: float
    well_powered: bool
    priors: ColocPriors


@claim("COLOC.POWER")
def coloc_power(
    pp_h3: float,
    pp_h4: float,
    *,
    priors: ColocPriors = ColocPriors(),
    power_threshold: float = 0.50,
) -> Result[ColocPowerOut]:
    """Assess locus colocalization power (PP.H3 + PP.H4) and conditional shared-signal ratio."""
    if not (0.0 <= pp_h3 <= 1.0) or not (0.0 <= pp_h4 <= 1.0) or (pp_h3 + pp_h4 > 1.0 + 1e-9):
        raise ValueError(f"Invalid posteriors: pp_h3={pp_h3}, pp_h4={pp_h4}")
    total = min(1.0, pp_h3 + pp_h4)
    ratio = pp_h4 / total if total > 0.0 else 0.0
    entry = coloc_power.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=ColocPowerOut(
            pp_h3=pp_h3,
            pp_h4=pp_h4,
            pp_h3_plus_h4=total,
            h4_given_h34=ratio,
            well_powered=total >= power_threshold,
            priors=priors,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.coloc.power.coloc_power",
            params={
                "p1": priors.p1,
                "p2": priors.p2,
                "p12": priors.p12,
                "power_threshold": power_threshold,
            },
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/coloc_power@1",
    )


@dataclass(frozen=True, slots=True)
class SeesawPowerOut:
    n_gwas: int
    n_eqtl: int
    r2_gwas: float
    r2_eqtl: float
    ncp_gwas: float
    ncp_eqtl: float
    bottleneck_arm: str
    min_ncp: float
    seesaw_adequate: bool


@claim("COLOC.SEESAW_POWER")
def seesaw_coloc_power_budget(
    n_gwas: int,
    n_eqtl: int,
    r2_gwas: float,
    r2_eqtl: float,
    *,
    min_ncp_threshold: float = 16.0,
) -> Result[SeesawPowerOut]:
    """P12-Seesaw-ST colocalization power budget balancing GWAS vs. eQTL non-centrality parameters.

    Colocalization power is governed by the bottleneck min(N_gwas * R^2_gwas, N_eqtl * R^2_eqtl).
    Flags SEESAW_UNDERPOWERED when the weaker arm falls below min_ncp_threshold (default 16.0, ~Z=4).
    """
    if n_gwas < 1 or n_eqtl < 1:
        raise ValueError("n_gwas and n_eqtl must be positive integers.")
    if not (0.0 <= r2_gwas <= 1.0) or not (0.0 <= r2_eqtl <= 1.0):
        raise ValueError("r2_gwas and r2_eqtl must lie in [0, 1].")
    if min_ncp_threshold <= 0.0 or not math.isfinite(min_ncp_threshold):
        raise ValueError("min_ncp_threshold must be finite and > 0.")

    ncp_g = float(n_gwas) * r2_gwas
    ncp_e = float(n_eqtl) * r2_eqtl
    bottleneck = "GWAS" if ncp_g <= ncp_e else "EQTL"
    min_ncp = min(ncp_g, ncp_e)
    adequate = min_ncp >= min_ncp_threshold

    flags: list[Flag] = []
    if not adequate:
        flags.append(
            Flag(
                FlagCode.SEESAW_UNDERPOWERED,
                {"bottleneck_arm": bottleneck, "min_ncp": min_ncp, "threshold": min_ncp_threshold},
            )
        )

    entry = seesaw_coloc_power_budget.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=SeesawPowerOut(
            n_gwas=n_gwas,
            n_eqtl=n_eqtl,
            r2_gwas=r2_gwas,
            r2_eqtl=r2_eqtl,
            ncp_gwas=ncp_g,
            ncp_eqtl=ncp_e,
            bottleneck_arm=bottleneck,
            min_ncp=min_ncp,
            seesaw_adequate=adequate,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.coloc.power.seesaw_coloc_power_budget",
            params={"n_gwas": n_gwas, "n_eqtl": n_eqtl, "min_ncp_threshold": min_ncp_threshold},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/seesaw_power@1",
    )

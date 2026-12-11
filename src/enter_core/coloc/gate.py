"""Fail-closed H0/H1/H2 colocalization promotion gate (fixes L1-L4; ADR-005, ADR-006; Oai280/A, Oai282/A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Set

from enter_core.claims.decorators import claim
from enter_core.coloc.power import ColocPriors
from enter_core.types.evidence import EvidentiaryStatus, GateOutcome, GeneticTier
from enter_core.types.lifted import Lifted
from enter_core.types.result import ExperimentalResult, Provenance, Result


@dataclass(frozen=True, slots=True)
class AssociationOut:
    gene: str
    established: bool
    fdr: float


@dataclass(frozen=True, slots=True)
class HeidiInput:
    p_heidi: float | Lifted[float]
    n_snps: int


def _reject_experimental(obj: object, name: str) -> None:
    if isinstance(obj, ExperimentalResult):
        raise TypeError(
            f"Gate parameter {name!r} received an ExperimentalResult; experimental outputs "
            "cannot gate or promote evidentiary tiers (ADR-005)."
        )


@claim("COLOC.GATE")
def promote_h1_to_h2(
    *,
    association: Result[AssociationOut],
    smr_fdr: float | Lifted[float],
    f_stat: float | Lifted[float],
    heidi: HeidiInput,
    pp_h4: float | Lifted[float],
    cone_compatible: bool | Lifted[bool],
    replicated_in: Set[str] | frozenset[str] = frozenset(),
    replication_policy: Mapping[str, Set[str] | frozenset[str]] | None = None,
    priors: ColocPriors = ColocPriors(),
    max_smr_fdr: float = 0.05,
    min_f_stat: float = 10.0,
    min_heidi_p: float = 0.05,
    min_heidi_snps: int = 3,
    min_pp_h4: float = 0.80,
) -> Result[EvidentiaryStatus]:
    """Evaluate fail-closed H0 -> H1 -> H2 promotion criteria.

    - Fix L1: cone_compatible must be bool or Lifted[bool]; floats/ints raise TypeError.
    - Fix L2: Unestablished association returns GeneticTier.H0_NO_EVIDENCE.
    - Fix L3: Gene-specific replication policy checks required cohorts.
    - Fix L4: HEIDI requires heidi.n_snps >= min_heidi_snps.
    - ADR-005: Any ExperimentalResult input raises TypeError.
    """
    for nm, val in (
        ("association", association),
        ("smr_fdr", smr_fdr),
        ("f_stat", f_stat),
        ("heidi", heidi),
        ("pp_h4", pp_h4),
        ("cone_compatible", cone_compatible),
    ):
        _reject_experimental(val, nm)

    if not isinstance(association, Result) or not isinstance(association.value, AssociationOut):
        raise TypeError("association must be Result[AssociationOut].")

    # Fix L1: reject floats/ints for cone_compatible
    if isinstance(cone_compatible, Lifted):
        if not cone_compatible.is_missing and not isinstance(cone_compatible.unwrap(), bool):
            raise TypeError("Lifted cone_compatible must wrap a bool, not a float or int.")
    elif not isinstance(cone_compatible, bool):
        raise TypeError(
            f"cone_compatible must be bool or Lifted[bool], got {type(cone_compatible).__name__} (fix L1)."
        )

    entry = promote_h1_to_h2.__enter_claim__  # type: ignore[attr-defined]
    prov = Provenance(
        claim_id=entry.id,
        function="enter_core.coloc.gate.promote_h1_to_h2",
        params={
            "gene": association.value.gene,
            "max_smr_fdr": max_smr_fdr,
            "min_f_stat": min_f_stat,
            "min_heidi_p": min_heidi_p,
            "min_heidi_snps": min_heidi_snps,
            "min_pp_h4": min_pp_h4,
            "priors": {"p1": priors.p1, "p2": priors.p2, "p12": priors.p12},
        },
        rubric=entry.to_rubric(),
    )

    # Fix L2: H0 if primary association is not established
    if not association.value.established:
        status = EvidentiaryStatus(
            tier=GeneticTier.H0_NO_EVIDENCE,
            gate=GateOutcome.FAILED,
            reasons=("ASSOCIATION_NOT_ESTABLISHED",),
            provenance=prov,
        )
        return Result(value=status, flags=(), provenance=prov, schema="enter_core/coloc_gate@1")

    undetermined: list[str] = []
    failed: list[str] = []

    def _unwrap_float(v: float | Lifted[float], label: str) -> float | None:
        if isinstance(v, Lifted):
            if v.is_missing:
                undetermined.append(f"{label}_MISSING:" + ",".join(sorted(r.value for r in v.reasons)))
                return None
            return float(v.unwrap())
        return float(v)

    smr_v = _unwrap_float(smr_fdr, "SMR_FDR")
    f_v = _unwrap_float(f_stat, "F_STAT")
    heidi_p_v = _unwrap_float(heidi.p_heidi, "HEIDI_P")
    h4_v = _unwrap_float(pp_h4, "PP_H4")

    if isinstance(cone_compatible, Lifted):
        if cone_compatible.is_missing:
            undetermined.append("CONE_COMPAT_MISSING:" + ",".join(sorted(r.value for r in cone_compatible.reasons)))
            cone_ok: bool | None = None
        else:
            cone_ok = bool(cone_compatible.unwrap())
    else:
        cone_ok = cone_compatible

    if cone_ok is False:
        failed.append("CONE_INCOMPATIBLE")
    if smr_v is not None and smr_v > max_smr_fdr:
        failed.append(f"SMR_FDR_EXCEEDED({smr_v:.4g}>{max_smr_fdr})")
    if f_v is not None and f_v < min_f_stat:
        failed.append(f"WEAK_INSTRUMENT_F({f_v:.2f}<{min_f_stat})")
    if heidi.n_snps < min_heidi_snps:
        undetermined.append(f"HEIDI_UNDERPOWERED_SNPS({heidi.n_snps}<{min_heidi_snps})")
    elif heidi_p_v is not None and heidi_p_v < min_heidi_p:
        failed.append(f"HEIDI_HETEROGENEITY({heidi_p_v:.4g}<{min_heidi_p})")
    if h4_v is not None and h4_v < min_pp_h4:
        failed.append(f"PP_H4_BELOW_THRESHOLD({h4_v:.3f}<{min_pp_h4})")

    # Fix L3: cohort-specific replication policy
    if replication_policy and association.value.gene in replication_policy:
        req = set(replication_policy[association.value.gene])
        missing_cohorts = sorted(req - set(replicated_in))
        if missing_cohorts:
            failed.append("MISSING_REQUIRED_REPLICATION:" + ",".join(missing_cohorts))

    if failed:
        ev = EvidentiaryStatus(
            tier=GeneticTier.H1_ASSOCIATION,
            gate=GateOutcome.FAILED,
            reasons=tuple(failed + undetermined),
            provenance=prov,
        )
    elif undetermined:
        ev = EvidentiaryStatus(
            tier=GeneticTier.H1_ASSOCIATION,
            gate=GateOutcome.UNDETERMINED,
            reasons=tuple(undetermined),
            provenance=prov,
        )
    else:
        ev = EvidentiaryStatus(
            tier=GeneticTier.H2_COLOC_CRITERIA_MET,
            gate=GateOutcome.PASSED,
            reasons=("ALL_H2_CRITERIA_MET",),
            provenance=prov,
        )
    return Result(value=ev, flags=(), provenance=prov, schema="enter_core/coloc_gate@1")

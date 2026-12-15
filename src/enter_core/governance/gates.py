"""Multi-axis evidence state vectors, 5-gate separation (G0-G4), and cross-study reconciliation (enter-core v1.1.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from enter_core.provenance.execution import ExecutionMode, check_execution_allowed
from enter_core.provenance.origin import EvidenceOrigin, is_empirical_promotable


class EvidenceAxisState(str, Enum):
    """Canonical state for each orthogonal scientific evidence axis."""

    SUPPORTED = "SUPPORTED"
    LOCALIZED_SUPPORT = "LOCALIZED_SUPPORT"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    NOT_MET = "NOT_MET"
    UNRESOLVED = "UNRESOLVED"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    NOT_RUN = "NOT_RUN"
    NOT_EVALUATED = "NOT_EVALUATED"
    EXCLUDED_NON_EMPIRICAL = "EXCLUDED_NON_EMPIRICAL"


@dataclass(frozen=True, slots=True)
class EvidenceStateVector:
    """10-axis orthogonal scientific evidence vector preventing H2 conflation."""

    association: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    fine_mapping: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    pairwise_colocalization: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    regional_robustness: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    multi_trait_colocalization: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    molecular_effector: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    cross_ancestry_replication: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    functional_validation: EvidenceAxisState = EvidenceAxisState.NOT_RUN
    clinical_efficacy: EvidenceAxisState = EvidenceAxisState.NOT_EVALUATED
    clinical_safety: EvidenceAxisState = EvidenceAxisState.NOT_EVALUATED

    def to_dict(self) -> dict[str, str]:
        return {
            "association": self.association.value,
            "fine_mapping": self.fine_mapping.value,
            "pairwise_colocalization": self.pairwise_colocalization.value,
            "regional_robustness": self.regional_robustness.value,
            "multi_trait_colocalization": self.multi_trait_colocalization.value,
            "molecular_effector": self.molecular_effector.value,
            "cross_ancestry_replication": self.cross_ancestry_replication.value,
            "functional_validation": self.functional_validation.value,
            "clinical_efficacy": self.clinical_efficacy.value,
            "clinical_safety": self.clinical_safety.value,
        }


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    UNDETERMINED = "UNDETERMINED"
    PROHIBITED = "PROHIBITED"
    NOT_RUN = "NOT_RUN"


@dataclass(frozen=True, slots=True)
class GateEvaluation:
    """Five-gate separation distinguishing pipeline execution (G0) from scientific support (G3/G4)."""

    g0_execution: GateStatus
    g1_integrity: GateStatus
    g2_statistical_validity: GateStatus
    g3_scientific_support: GateStatus
    g4_replication: GateStatus
    empirical_promotion_allowed: bool
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "G0_execution": self.g0_execution.value,
            "G1_integrity": self.g1_integrity.value,
            "G2_statistical_validity": self.g2_statistical_validity.value,
            "G3_scientific_support": self.g3_scientific_support.value,
            "G4_replication": self.g4_replication.value,
            "empirical_promotion_allowed": self.empirical_promotion_allowed,
            "notes": list(self.notes),
        }


def evaluate_five_gates(
    *,
    execution_completed: bool,
    origin: EvidenceOrigin,
    mode: ExecutionMode = ExecutionMode.EMPIRICAL_STRICT,
    statistical_valid: bool | None = True,
    scientific_supported: bool | None = False,
    replicated_independently: bool | None = None,
) -> GateEvaluation:
    """Evaluate G0-G4 independently so pipeline completion never implies scientific certification."""
    notes: list[str] = []
    g0 = GateStatus.PASS if execution_completed else GateStatus.FAIL

    empirical_ok = check_execution_allowed(
        mode, origin, for_promotion=True, raise_on_violation=False
    )
    if is_empirical_promotable(origin):
        g1 = GateStatus.PASS if empirical_ok else GateStatus.REVIEW_REQUIRED
    else:
        g1 = GateStatus.FAIL
        notes.append(f"Non-empirical origin ({origin.value}) prohibits empirical promotion.")

    if statistical_valid is True:
        g2 = GateStatus.PASS
    elif statistical_valid is False:
        g2 = GateStatus.FAIL
    else:
        g2 = GateStatus.REVIEW_REQUIRED

    if not empirical_ok:
        g3 = GateStatus.PROHIBITED
    elif scientific_supported is True and g2 == GateStatus.PASS:
        g3 = GateStatus.PASS
    elif scientific_supported is False:
        g3 = GateStatus.FAIL
    else:
        g3 = GateStatus.UNDETERMINED

    if replicated_independently is True and empirical_ok:
        g4 = GateStatus.PASS
    elif replicated_independently is False:
        g4 = GateStatus.FAIL
    else:
        g4 = GateStatus.UNDETERMINED

    promo = (
        g0 == GateStatus.PASS
        and g1 == GateStatus.PASS
        and g2 == GateStatus.PASS
        and g3 == GateStatus.PASS
    )
    return GateEvaluation(
        g0_execution=g0,
        g1_integrity=g1,
        g2_statistical_validity=g2,
        g3_scientific_support=g3,
        g4_replication=g4,
        empirical_promotion_allowed=promo,
        notes=tuple(notes),
    )


@dataclass(frozen=True, slots=True)
class StudyFinding:
    """Comparable study finding record for cross-study reconciliation."""

    study_id: str
    entity_id: str
    estimand: str
    verdict: str
    origin: EvidenceOrigin
    density_class: str = "UNKNOWN"
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReconciliationRecord:
    """Reconciled cross-study state for a single entity and estimand."""

    entity_id: str
    estimand: str
    reconciled_state: str
    contradiction_detected: bool
    contributing_studies: tuple[str, ...]
    rationale: str


def reconcile_studies(
    findings: Sequence[StudyFinding],
    *,
    policy: str = "empirical_strict",
) -> list[ReconciliationRecord]:
    """Automatically detect cross-study contradictions on matching (entity_id, estimand) pairs."""
    grouped: dict[tuple[str, str], list[StudyFinding]] = {}
    for f in findings:
        grouped.setdefault((f.entity_id, f.estimand), []).append(f)

    records: list[ReconciliationRecord] = []
    for (entity_id, estimand), items in sorted(grouped.items()):
        studies = tuple(i.study_id for i in items)
        empirical_items = [i for i in items if is_empirical_promotable(i.origin)]
        non_emp_items = [i for i in items if not is_empirical_promotable(i.origin)]

        if policy == "empirical_strict" and not empirical_items:
            records.append(
                ReconciliationRecord(
                    entity_id=entity_id,
                    estimand=estimand,
                    reconciled_state="EXCLUDED_NON_EMPIRICAL",
                    contradiction_detected=bool(non_emp_items),
                    contributing_studies=studies,
                    rationale="All findings derive from simulated, synthetic, or benchmark provenance.",
                )
            )
            continue

        verdicts = {i.verdict for i in empirical_items}
        dense_items = [i for i in empirical_items if "DENSE" in i.density_class.upper()]
        if len(verdicts) == 1 and not non_emp_items:
            only_v = next(iter(verdicts))
            records.append(
                ReconciliationRecord(
                    entity_id=entity_id,
                    estimand=estimand,
                    reconciled_state=only_v,
                    contradiction_detected=False,
                    contributing_studies=studies,
                    rationale="All empirical studies agree on estimand verdict.",
                )
            )
        elif dense_items:
            dense_verdicts = {i.verdict for i in dense_items}
            if len(dense_verdicts) == 1:
                dv = next(iter(dense_verdicts))
                records.append(
                    ReconciliationRecord(
                        entity_id=entity_id,
                        estimand=estimand,
                        reconciled_state=dv,
                        contradiction_detected=True,
                        contributing_studies=studies,
                        rationale=(
                            f"Dense empirical audit ({dv}) supersedes conflicting sparse or "
                            f"non-empirical verdicts ({sorted(verdicts)})."
                        ),
                    )
                )
            else:
                records.append(
                    ReconciliationRecord(
                        entity_id=entity_id,
                        estimand=estimand,
                        reconciled_state="UNRESOLVED_CONTRADICTION",
                        contradiction_detected=True,
                        contributing_studies=studies,
                        rationale=f"Multiple dense audits disagree: {sorted(dense_verdicts)}.",
                    )
                )
        else:
            records.append(
                ReconciliationRecord(
                    entity_id=entity_id,
                    estimand=estimand,
                    reconciled_state="UNRESOLVED_CONTRADICTION",
                    contradiction_detected=True,
                    contributing_studies=studies,
                    rationale=f"Conflicting verdicts across studies: {sorted(verdicts)}.",
                )
            )
    return records

"""Section 11: Namespaced evidence vocabulary, 8-axis ScientificEvidence, partial order, and ESI-001..018."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from enter_core.types.evidence import BAR_INCREMENT


class ColocHypothesis(str, Enum):
    H0 = "COLOC.H0"
    H1 = "COLOC.H1"
    H2 = "COLOC.H2"
    H3 = "COLOC.H3"
    H4 = "COLOC.H4"


class AssociationState(str, Enum):
    SUPPORTED = "ASSOCIATION.SUPPORTED"
    NOMINAL = "ASSOCIATION.NOMINAL"
    INCONCLUSIVE = "ASSOCIATION.INCONCLUSIVE"
    NOT_EVALUATED = "ASSOCIATION.NOT_EVALUATED"


class ReplicationState(str, Enum):
    INDEPENDENT = "REPLICATION.INDEPENDENT"
    OVERLAPPING = "REPLICATION.OVERLAPPING"
    CROSS_TISSUE_ONLY = "REPLICATION.CROSS_TISSUE_ONLY"
    NOT_RUN = "REPLICATION.NOT_RUN"
    SOURCE_UNAVAILABLE = "REPLICATION.SOURCE_UNAVAILABLE"


class MeasurementState(str, Enum):
    VALID = "MEASUREMENT.VALID"
    AMBIGUOUS = "MEASUREMENT.AMBIGUOUS"
    INVALID = "MEASUREMENT.INVALID"
    NOT_EVALUATED = "MEASUREMENT.NOT_EVALUATED"


class MechanismState(str, Enum):
    HYPOTHESIZED = "MECHANISM.HYPOTHESIZED"
    NOT_TESTED = "MECHANISM.NOT_TESTED"
    EXPERIMENTAL_PERTURBATION_VERIFIED = "MECHANISM.EXPERIMENTAL_PERTURBATION_VERIFIED"


class GateCheckState(str, Enum):
    """Fail-closed validation gate states replacing `not np.isfinite(p) or p < 0.05` (Section 3.4 / ESI-002)."""

    PASS = "PASS"
    FAIL = "FAIL"
    MISSING = "MISSING"
    NOT_RUN = "NOT_RUN"
    UNDERPOWERED = "UNDERPOWERED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID = "INVALID"


def can_promote_gate(
    required_checks: Mapping[str, GateCheckState],
    *,
    optional_checks: Mapping[str, GateCheckState] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed promotion evaluator (ESI-002).

    MISSING, NOT_RUN, INVALID, UNDERPOWERED, and FAIL on any required check strictly block promotion.
    """
    blocking: list[str] = []
    for name, state in required_checks.items():
        if state is not GateCheckState.PASS:
            blocking.append(f"{name}:{state.value}")
    if optional_checks:
        for name, state in optional_checks.items():
            if state is GateCheckState.INVALID:
                blocking.append(f"optional.{name}:{state.value}")
    return (len(blocking) == 0, tuple(blocking))


@dataclass(frozen=True, slots=True)
class EvidenceWitness:
    """Machine-verifiable witness backing a specific claim (Principle III / CORE-009)."""

    witness_id: str
    description: str
    state: GateCheckState
    source_digest: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class AxisAssessment:
    """Single-axis assessment within the Eight-Axis ScientificEvidence object."""

    axis: str
    status: str
    strength_rank: int | None  # None = unranked / incomparable
    witnesses: tuple[EvidenceWitness, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "status": self.status,
            "strength_rank": self.strength_rank,
            "witnesses": [
                {
                    "witness_id": w.witness_id,
                    "description": w.description,
                    "state": w.state.value,
                    "source_digest": w.source_digest,
                    "detail": w.detail,
                }
                for w in self.witnesses
            ],
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class ScientificEvidence:
    """Eight-axis evidence object preserving distinct premises and BAR_INCREMENT = 0 (Section 11.2).

    Mechanism and clinical axes are structurally decoupled and never auto-derived from
    association, localization, or observational axes.
    """

    entity_id: str
    measurement: AxisAssessment
    association: AxisAssessment
    localization: AxisAssessment
    replication: AxisAssessment
    robustness: AxisAssessment
    temporal: AxisAssessment
    mechanism: AxisAssessment
    clinical: AxisAssessment
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"BAR_INCREMENT invariant violated: must be 0, got {self.bar_increment}")

    def axes(self) -> tuple[AxisAssessment, ...]:
        return (
            self.measurement,
            self.association,
            self.localization,
            self.replication,
            self.robustness,
            self.temporal,
            self.mechanism,
            self.clinical,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "bar_increment": self.bar_increment,
            "axes": {a.axis: a.to_dict() for a in self.axes()},
        }


class EvidenceOrder(str, Enum):
    """Partial-order comparison result (Principle IV: incomparability is legitimate)."""

    LESS = "LESS"
    GREATER = "GREATER"
    EQUAL = "EQUAL"
    INCOMPARABLE = "INCOMPARABLE"


def compare_evidence(a: ScientificEvidence, b: ScientificEvidence) -> EvidenceOrder:
    """Partial-order comparison across comparable ranked axes; returns INCOMPARABLE on tradeoffs."""
    a_better = False
    b_better = False
    for ax_a, ax_b in zip(a.axes(), b.axes()):
        if ax_a.strength_rank is None or ax_b.strength_rank is None:
            if ax_a.status != ax_b.status:
                return EvidenceOrder.INCOMPARABLE
            continue
        if ax_a.strength_rank > ax_b.strength_rank:
            a_better = True
        elif ax_b.strength_rank > ax_a.strength_rank:
            b_better = True
    if a_better and b_better:
        return EvidenceOrder.INCOMPARABLE
    if a_better:
        return EvidenceOrder.GREATER
    if b_better:
        return EvidenceOrder.LESS
    return EvidenceOrder.EQUAL


@dataclass(frozen=True, slots=True)
class ScientificInvariant:
    """Machine-readable ENTER-SIS 2.0 invariant specification (ESI-001 through ESI-018)."""

    invariant_id: str
    statement: str
    category: str


class InvariantViolation(RuntimeError):
    """Raised when one or more ESI-001..018 invariants are violated."""


ESI_INVARIANTS: tuple[ScientificInvariant, ...] = (
    ScientificInvariant("ESI-001", "Missing measurement is not an observed zero", "missingness"),
    ScientificInvariant("ESI-002", "Missing required validation cannot produce a passing decision", "gating"),
    ScientificInvariant("ESI-003", "Prediction weights are not marginal QTL effects", "domain"),
    ScientificInvariant("ESI-004", "Colocalization is not replication", "replication"),
    ScientificInvariant("ESI-005", "Multiple analyses of one cohort are not independent cohorts", "replication"),
    ScientificInvariant("ESI-006", "Nonsignificance is not equivalence", "inference"),
    ScientificInvariant("ESI-007", "Association is not functional mechanism", "governance"),
    ScientificInvariant("ESI-008", "Transcript abundance is not protein activity", "measurement"),
    ScientificInvariant("ESI-009", "Spatial proximity is not cellular communication", "spatial"),
    ScientificInvariant("ESI-010", "Physical bins are not LD measurements", "ld"),
    ScientificInvariant("ESI-011", "Cis-window enrichment is not partitioned heritability", "ldsc"),
    ScientificInvariant("ESI-012", "Annotation changes do not establish read discard", "measurement"),
    ScientificInvariant("ESI-013", "Experimental diagnostics cannot promote production evidence", "governance"),
    ScientificInvariant("ESI-014", "Repeated samples do not increase independent donor counts", "design"),
    ScientificInvariant("ESI-015", "Rounded values cannot determine inferential decisions", "numerics"),
    ScientificInvariant("ESI-016", "An imported backend is not an executed backend", "provenance"),
    ScientificInvariant("ESI-017", "A failed replication attempt is not negative replication", "replication"),
    ScientificInvariant("ESI-018", "Missing information cannot silently strengthen a claim", "gating"),
)


def verify_invariants(
    checks: Mapping[str, bool],
    *,
    raise_on_violation: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Verify a mapping of {ESI-xxx: passed_bool} against the canonical ESI registry."""
    known = {inv.invariant_id: inv.statement for inv in ESI_INVARIANTS}
    violations: list[str] = []
    for inv_id, ok in checks.items():
        if inv_id not in known:
            violations.append(f"UNKNOWN_INVARIANT:{inv_id}")
        elif not ok:
            violations.append(f"{inv_id}: {known[inv_id]}")
    if violations and raise_on_violation:
        raise InvariantViolation("; ".join(violations))
    return (len(violations) == 0, tuple(violations))

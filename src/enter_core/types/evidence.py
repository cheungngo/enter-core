"""Orthogonal evidence lattice and structural BAR_INCREMENT=0 guarantee (ADR-006; Oai280/A, Oai282/A)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Mapping

from enter_core.types.result import Provenance

# Display-only constant; non-transfer is enforced structurally by disjoint types.
BAR_INCREMENT: Final[int] = 0


class GeneticTier(int, Enum):
    """Genetic evidentiary tier — structurally isolated from ClinicalEvidence.

    H0_NO_EVIDENCE (0) < H1_ASSOCIATION (1) < H2_FINEMAPPED (2) < H2_COLOC_CRITERIA_MET (3).
    """

    H0_NO_EVIDENCE = 0
    H1_ASSOCIATION = 1
    H2_FINEMAPPED = 2
    H2_COLOC_CRITERIA_MET = 3


class GateOutcome(str, Enum):
    """Fail-closed outcome for an evidentiary promotion gate."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    UNDETERMINED = "UNDETERMINED"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass(frozen=True, slots=True)
class ClinicalEvidence:
    """Orthogonal clinical/translational evidence record (never promotes GeneticTier)."""

    source_id: str
    modality: str
    summary: str
    effect_direction: str = "UNSPECIFIED"

    def to_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "modality": self.modality,
            "summary": self.summary,
            "effect_direction": self.effect_direction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClinicalEvidence:
        return cls(
            source_id=str(data["source_id"]),
            modality=str(data["modality"]),
            summary=str(data["summary"]),
            effect_direction=str(data.get("effect_direction", "UNSPECIFIED")),
        )


@dataclass(frozen=True, slots=True)
class GeneticEvidence:
    """Multidimensional genetic evidence profile separating independent scientific axes (EC-073)."""

    association: GateOutcome
    fine_mapping: GateOutcome
    colocalization: GateOutcome
    replication: GateOutcome
    domain_compatibility: GateOutcome
    statistical_validity: GateOutcome
    provenance: Provenance

    def project_tier(self) -> GeneticTier:
        """Conservative projection onto GeneticTier without collapsing orthogonal axes."""
        if (
            self.statistical_validity is not GateOutcome.PASSED
            or self.domain_compatibility is not GateOutcome.PASSED
            or self.association is not GateOutcome.PASSED
        ):
            return GeneticTier.H0_NO_EVIDENCE
        if self.colocalization is GateOutcome.PASSED and self.fine_mapping is GateOutcome.PASSED:
            return GeneticTier.H2_COLOC_CRITERIA_MET
        if self.fine_mapping is GateOutcome.PASSED:
            return GeneticTier.H2_FINEMAPPED
        return GeneticTier.H1_ASSOCIATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "association": self.association.value,
            "fine_mapping": self.fine_mapping.value,
            "colocalization": self.colocalization.value,
            "replication": self.replication.value,
            "domain_compatibility": self.domain_compatibility.value,
            "statistical_validity": self.statistical_validity.value,
            "projected_tier": self.project_tier().name,
            "bar_increment": BAR_INCREMENT,
            "provenance": self.provenance.to_dict(),
        }


    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GeneticEvidence:
        return cls(
            association=GateOutcome(str(data["association"])),
            fine_mapping=GateOutcome(str(data["fine_mapping"])),
            colocalization=GateOutcome(str(data["colocalization"])),
            replication=GateOutcome(str(data["replication"])),
            domain_compatibility=GateOutcome(str(data["domain_compatibility"])),
            statistical_validity=GateOutcome(str(data["statistical_validity"])),
            provenance=Provenance(
                claim_id=str(data.get("provenance", {}).get("claim_id", "UNKNOWN")),
                function=str(data.get("provenance", {}).get("function", "UNKNOWN")),
                enter_core_version=str(data.get("provenance", {}).get("enter_core_version", "1.0.0")),
                params=dict(data.get("provenance", {}).get("params", {})),
                input_digests=dict(data.get("provenance", {}).get("input_digests", {})),
            ),
        )

@dataclass(frozen=True, slots=True)
class EvidentiaryStatus:
    """Combined evidentiary record with orthogonal genetic tier and clinical attachments."""

    tier: GeneticTier
    gate: GateOutcome
    reasons: tuple[str, ...]
    provenance: Provenance
    clinical: tuple[ClinicalEvidence, ...] = ()

    def attach_clinical(self, *records: ClinicalEvidence) -> EvidentiaryStatus:
        """Attach clinical evidence without altering genetic tier or gate outcome."""
        for rec in records:
            if not isinstance(rec, ClinicalEvidence):
                raise TypeError(f"Expected ClinicalEvidence, got {type(rec).__name__}")
        return EvidentiaryStatus(
            tier=self.tier,
            gate=self.gate,
            reasons=self.reasons,
            provenance=self.provenance,
            clinical=self.clinical + tuple(records),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.name,
            "tier_value": int(self.tier.value),
            "gate": self.gate.value,
            "reasons": list(self.reasons),
            "clinical": [c.to_dict() for c in self.clinical],
            "bar_increment": BAR_INCREMENT,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidentiaryStatus:
        prov_d = data.get("provenance", {})
        prov = Provenance(
            claim_id=str(prov_d.get("claim_id", "UNKNOWN")),
            function=str(prov_d.get("function", "UNKNOWN")),
            enter_core_version=str(prov_d.get("enter_core_version", "1.0.0")),
            params=dict(prov_d.get("params", {})),
            input_digests=dict(prov_d.get("input_digests", {})),
        )
        return cls(
            tier=GeneticTier[str(data["tier"])],
            gate=GateOutcome(str(data["gate"])),
            reasons=tuple(str(r) for r in data.get("reasons", ())),
            provenance=prov,
            clinical=tuple(ClinicalEvidence.from_dict(c) for c in data.get("clinical", ())),
        )

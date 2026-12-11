"""Orthogonal evidence lattice and structural BAR_INCREMENT=0 guarantee (ADR-006; Oai280/A, Oai282/A)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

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

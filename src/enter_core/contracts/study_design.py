"""CORE-03 & CORE-08: Explicit study design, hierarchical sample identity, and chromosome-domain contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class StudyDesignViolation(ValueError):
    """Raised when a study design or donor hierarchy invariant is violated (ESI-014)."""


@dataclass(frozen=True, slots=True)
class StudyDesign:
    """Explicit statistical study design metadata (CORE-03)."""

    study_id: str
    independent_unit: str
    sampling_unit: str
    repeated_measure_unit: str | None
    treatment_assignment: str
    paired: bool
    longitudinal: bool
    randomized: bool
    overlap_status: str = "UNKNOWN"

    def __post_init__(self) -> None:
        if not self.study_id.strip():
            raise StudyDesignViolation("study_id must be non-empty.")
        if not self.independent_unit.strip():
            raise StudyDesignViolation("independent_unit must be explicitly declared (e.g. 'donor').")
        if self.treatment_assignment.strip().lower() in {"", "none"}:
            raise StudyDesignViolation(
                "treatment_assignment must be explicit (e.g. 'treated', 'untreated', 'observational', 'unknown'); "
                "unknown status must never silently default to untreated."
            )


@dataclass(frozen=True, slots=True)
class SampleIdentity:
    """Hierarchical sample identity separating Donor > Visit > Biopsy > Library (CORE-03 / ESI-014)."""

    cohort_id: str
    donor_id: str
    visit_id: str
    biopsy_id: str
    library_id: str
    identity_status: str = "VERIFIED_MANIFEST"
    condition: str = "UNSPECIFIED"

    def __post_init__(self) -> None:
        if self.identity_status == "VERIFIED_MANIFEST" and not self.donor_id.strip():
            raise StudyDesignViolation("Verified SampleIdentity requires non-empty donor_id.")


@dataclass(frozen=True, slots=True)
class DonorHierarchyAudit:
    """Audit summary of hierarchical sample identities and pairing completeness."""

    n_libraries: int
    n_biopsies: int
    n_unique_donors: int
    n_inferred_fallback_donors: int
    library_equals_donor_count: int
    paired_donors: tuple[str, ...]
    unpaired_donors: tuple[str, ...]
    warnings: tuple[str, ...]
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_libraries": self.n_libraries,
            "n_biopsies": self.n_biopsies,
            "n_unique_donors": self.n_unique_donors,
            "n_inferred_fallback_donors": self.n_inferred_fallback_donors,
            "library_equals_donor_count": self.library_equals_donor_count,
            "paired_donors": list(self.paired_donors),
            "unpaired_donors": list(self.unpaired_donors),
            "warnings": list(self.warnings),
            "valid": self.valid,
        }


def validate_donor_hierarchy(
    samples: Sequence[SampleIdentity],
    *,
    design: StudyDesign | None = None,
    allow_library_fallback: bool = False,
) -> DonorHierarchyAudit:
    """Validate donor hierarchy and pairing without allowing library IDs to masquerade as donors (ESI-014)."""
    if not samples:
        raise StudyDesignViolation("Cannot audit empty sample manifest.")

    libs = {s.library_id for s in samples}
    biopsies = {(s.donor_id, s.biopsy_id) for s in samples}
    donors = {s.donor_id for s in samples}
    inferred = sum(1 for s in samples if s.identity_status.upper() != "VERIFIED_MANIFEST")
    lib_eq_donor = sum(1 for s in samples if s.donor_id == s.library_id and s.identity_status.upper() != "VERIFIED_MANIFEST")

    warnings: list[str] = []
    valid = True

    if lib_eq_donor > 0 and not allow_library_fallback:
        valid = False
        warnings.append(
            f"ESI-014 violation: {lib_eq_donor} samples fell back to library_id as donor_id without manifest verification."
        )
    if inferred > 0:
        warnings.append(f"{inferred}/{len(samples)} samples have non-manifest identity_status.")

    by_donor: dict[str, set[str]] = {}
    for s in samples:
        by_donor.setdefault(s.donor_id, set()).add(s.condition)

    paired_donors = tuple(sorted(d for d, conds in by_donor.items() if len(conds) >= 2))
    unpaired_donors = tuple(sorted(d for d, conds in by_donor.items() if len(conds) < 2))

    if design is not None and design.paired and unpaired_donors:
        warnings.append(
            f"Paired design '{design.study_id}' has {len(unpaired_donors)} unpaired donor(s): {list(unpaired_donors)}."
        )

    return DonorHierarchyAudit(
        n_libraries=len(libs),
        n_biopsies=len(biopsies),
        n_unique_donors=len(donors),
        n_inferred_fallback_donors=inferred,
        library_equals_donor_count=lib_eq_donor,
        paired_donors=paired_donors,
        unpaired_donors=unpaired_donors,
        warnings=tuple(warnings),
        valid=valid,
    )


class ChromosomeDomain(str, Enum):
    """Explicit chromosome domain contract (CORE-08 / LDSC-09)."""

    AUTOSOMAL = "AUTOSOMAL"
    CHRX_NON_PAR = "CHRX_NON_PAR"
    CHRX_PAR1 = "CHRX_PAR1"
    CHRX_PAR2 = "CHRX_PAR2"
    CHRY = "CHRY"
    MITOCHONDRIAL = "MITOCHONDRIAL"


class ChromosomeFailureReason(str, Enum):
    """Distinct failure states for genomic coordinate and chromosome-domain resolution."""

    COORDINATE_UNRESOLVED = "COORDINATE_UNRESOLVED"
    ASSEMBLY_MISMATCH = "ASSEMBLY_MISMATCH"
    PAR_REFERENCE_UNAVAILABLE = "PAR_REFERENCE_UNAVAILABLE"
    CHROMOSOME_X_UNSUPPORTED = "CHROMOSOME_X_UNSUPPORTED"
    NO_VARIANTS_IN_REGION = "NO_VARIANTS_IN_REGION"
    NO_VALID_VARIANTS_AFTER_QC = "NO_VALID_VARIANTS_AFTER_QC"


@dataclass(frozen=True, slots=True)
class GenomeDomainContract:
    """Explicit genome build, chromosome domain, and reference compatibility contract (CORE-08)."""

    genome_build: str
    chromosome_domain: ChromosomeDomain
    reference_panel: str
    method_validated_for_domain: bool
    sex_composition: str = "MIXED_UNSPECIFIED"
    dosage_convention: str = "ADDITIVE_0_2"
    failure_reason: ChromosomeFailureReason | None = None

    def is_eligible(self) -> bool:
        return self.method_validated_for_domain and self.failure_reason is None

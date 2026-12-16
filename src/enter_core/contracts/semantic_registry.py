"""ENTER-SIS 2.0 Canonical Semantic Registry, Availability Algebra, Uncertainty Types,
Execution Witnesses, Precision Budgets, Calibration Certificates & Study Manifests
(EC-3, EC-4, EC-7, EC-8, EC-9, EC-10, EC-11, EC-12, EC-14).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from enter_core.types.lifted import Lifted, MissingReason


# ---------------------------------------------------------------------------
# EC-11: Canonical Statistical Method Identity
# ---------------------------------------------------------------------------
CANONICAL_METHOD_IDS: dict[str, str] = {
    "bh_fdr": "multiplicity.bh.v1",
    "acat": "combine.acat.logspace.v1",
    "wald_mr": "mr.wald.first_order.v1",
    "ivw_fixed": "mr.ivw.fixed.v1",
    "ivw_mre": "mr.ivw.mre.v1",
    "steiger_dependent_r": "correlation.steiger.dependent.v1",
    "steiger_directionality": "mr.steiger.directionality.v1",
    "coloc_abf": "coloc.pairwise.abf.v1",
    "cis_window_chi2": "enrichment.cis_window.chi2.v1",
    "stratified_ldsc": "ldsc.partitioned.v1",
}


# ---------------------------------------------------------------------------
# EC-3 & EC-7: Canonical Semantic Registry (Condition != Decision != Action)
# ---------------------------------------------------------------------------
SEMANTIC_CODE_REGISTRY: dict[str, dict[str, Any]] = {
    "ALLELE.PALINDROMIC_AMBIGUOUS": {
        "kind": "condition",
        "description": "Palindromic variant allele orientation cannot be resolved from frequency",
        "aliases": ["PALINDROMIC_AMBIGUOUS", "palindromic_ambiguous"],
        "allowed_actions": ["EXCLUDE", "REQUEST_ADDITIONAL_INFORMATION"],
    },
    "ALLELE.PALINDROMIC_DROPPED": {
        "kind": "action",
        "description": "Palindromic variant excluded due to unresolvable orientation",
        "aliases": ["PALINDROMIC_DROPPED", "palindromic_dropped"],
        "allowed_actions": [],
    },
    "SOURCE.UNAVAILABLE": {
        "kind": "availability",
        "description": "External QTL/GWAS/expression source was unavailable or failed retrieval",
        "aliases": ["SOURCE_UNAVAILABLE", "NONE", "FETCH_FAILED"],
        "allowed_actions": ["RECORD_UNAVAILABLE"],
    },
    "SOURCE.NOT_PROFILED": {
        "kind": "availability",
        "description": "Target gene or tissue was not profiled in the reference dataset",
        "aliases": ["NOT_PROFILED", "not_profiled"],
        "allowed_actions": ["RECORD_NOT_PROFILED"],
    },
    "OVERLAP.NONE": {
        "kind": "availability",
        "description": "Zero harmonized variants overlapped between exposure and outcome",
        "aliases": ["NO_OVERLAP_SNPS", "insufficient_shared_snps", "missing_snp", "NO_OVERLAP"],
        "allowed_actions": ["RECORD_NO_OVERLAP"],
    },
    "INSTRUMENT.WEAK": {
        "kind": "information",
        "description": "Measured instrument F-statistic is below eligibility threshold (requires measured F)",
        "aliases": ["WEAK_INSTRUMENT", "WEAK_IV_UNDERPOWERED"],
        "allowed_actions": ["FLAG_INCONCLUSIVE"],
    },
    "GEOMETRY.CONE_DISCORDANT": {
        "kind": "condition",
        "description": "Signed effect directions violate biological cone compatibility",
        "aliases": ["CONE_DISCORDANT", "CONE_DISCORDANCE", "cone_discordant"],
        "allowed_actions": ["FLAG_DISCORDANT"],
    },
    "SOLVER.NON_CONVERGED": {
        "kind": "execution",
        "description": "Iterative numerical solver did not converge within tolerance",
        "aliases": ["NON_CONVERGED", "NONCONVERGED", "non_converged"],
        "allowed_actions": ["RECORD_NON_CONVERGED"],
    },
}

_ALIAS_INDEX: dict[str, str] = {}
for _canon, _meta in SEMANTIC_CODE_REGISTRY.items():
    _ALIAS_INDEX[_canon] = _canon
    for _alias in _meta["aliases"]:
        _ALIAS_INDEX[_alias] = _canon


@dataclass(frozen=True)
class SemanticResolution:
    """Result of resolving a legacy or canonical semantic reason code."""

    canonical_code: str
    kind: str
    is_known: bool
    lossy_warning: str | None = None


def resolve_semantic_code(raw_code: str) -> SemanticResolution:
    """Resolve a semantic code without collapsing distinct condition vs action concepts (EC-7)."""
    if raw_code in _ALIAS_INDEX:
        canon = _ALIAS_INDEX[raw_code]
        return SemanticResolution(
            canonical_code=canon,
            kind=SEMANTIC_CODE_REGISTRY[canon]["kind"],
            is_known=True,
            lossy_warning=None,
        )
    # Unknown codes are retained as extensions, never silently discarded
    return SemanticResolution(
        canonical_code=f"EXT.{raw_code}",
        kind="unknown_extension",
        is_known=False,
        lossy_warning=f"Unknown semantic code retained as extension: {raw_code}",
    )


# ---------------------------------------------------------------------------
# EC-8: Multidimensional Scientific Availability Algebra
# ---------------------------------------------------------------------------
class AvailabilityDim(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    PARTIAL = "PARTIAL"


class ObservationDim(str, Enum):
    OBSERVED = "OBSERVED"
    NOT_MEASURED = "NOT_MEASURED"
    NOT_RUN = "NOT_RUN"


class QualityDim(str, Enum):
    VALID = "VALID"
    INVALID = "INVALID"
    AMBIGUOUS = "AMBIGUOUS"


class IdentifiabilityDim(str, Enum):
    IDENTIFIED = "IDENTIFIED"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    UNKNOWN = "UNKNOWN"


class InformationDim(str, Enum):
    ADEQUATE = "ADEQUATE"
    LIMITED = "LIMITED"
    UNKNOWN = "UNKNOWN"


class InferenceDim(str, Enum):
    SUPPORTED = "SUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_TESTED = "NOT_TESTED"


class ExecutionDim(str, Enum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class ScientificAvailabilityState:
    """Multidimensional availability state separating missingness from weak instruments (EC-8)."""

    availability: AvailabilityDim
    observation: ObservationDim
    quality: QualityDim
    identifiability: IdentifiabilityDim
    information: InformationDim
    inference: InferenceDim
    execution: ExecutionDim
    reason_code: str
    measured_f: Lifted[float] = field(default_factory=lambda: Lifted.missing(MissingReason.NOT_EVALUATED))

    def validate(self) -> None:
        """Enforce EC-3/EC-8 invariant: absent source cannot be labeled weak instrument."""
        resolved = resolve_semantic_code(self.reason_code).canonical_code
        if resolved == "INSTRUMENT.WEAK":
            if self.availability != AvailabilityDim.AVAILABLE or self.observation != ObservationDim.OBSERVED:
                raise ValueError(
                    "EC-3/EC-8 violation: absent or unmeasured source cannot be labeled INSTRUMENT.WEAK"
                )
            if self.measured_f.is_missing:
                raise ValueError(
                    "EC-3/EC-8 violation: INSTRUMENT.WEAK requires a finite measured F-statistic"
                )

    @classmethod
    def source_unavailable(cls, reason: str = "SOURCE.UNAVAILABLE") -> "ScientificAvailabilityState":
        return cls(
            availability=AvailabilityDim.UNAVAILABLE,
            observation=ObservationDim.NOT_MEASURED,
            quality=QualityDim.INVALID,
            identifiability=IdentifiabilityDim.UNKNOWN,
            information=InformationDim.UNKNOWN,
            inference=InferenceDim.NOT_TESTED,
            execution=ExecutionDim.SKIPPED,
            reason_code=reason,
            measured_f=Lifted.missing(MissingReason.NOT_PROFILED),
        )

    @classmethod
    def weak_instrument(cls, measured_f: float) -> "ScientificAvailabilityState":
        if not math.isfinite(measured_f) or measured_f < 0.0:
            raise ValueError("weak_instrument requires a finite non-negative measured F")
        state = cls(
            availability=AvailabilityDim.AVAILABLE,
            observation=ObservationDim.OBSERVED,
            quality=QualityDim.VALID,
            identifiability=IdentifiabilityDim.IDENTIFIED,
            information=InformationDim.LIMITED,
            inference=InferenceDim.INCONCLUSIVE,
            execution=ExecutionDim.COMPLETED,
            reason_code="INSTRUMENT.WEAK",
            measured_f=Lifted.of(float(measured_f)),
        )
        state.validate()
        return state


# ---------------------------------------------------------------------------
# EC-9: Scientific Uncertainty Type System
# ---------------------------------------------------------------------------
class UncertaintyOrigin(str, Enum):
    REPORTED = "reported"
    MODEL_ESTIMATED = "model_estimated"
    ANALYTICALLY_DERIVED = "analytically_derived"
    APPROXIMATED = "approximated"
    BOOTSTRAPPED = "bootstrapped"
    IMPUTED = "imputed"
    UNAVAILABLE = "unavailable"


class ParameterKind(str, Enum):
    MARGINAL_EFFECT = "marginal_effect"
    CONDITIONAL_EFFECT = "conditional_effect"
    PREDICTION_WEIGHT = "prediction_weight"
    POSTERIOR_MEAN = "posterior_mean"
    ASSOCIATION_SCORE = "association_score"


class ParameterEligibilityError(ValueError):
    """Raised when an incompatible parameter kind or synthetic uncertainty enters MR."""


def validate_mr_parameter_eligibility(
    parameter_kind: ParameterKind,
    uncertainty_origin: UncertaintyOrigin,
    *,
    allow_approximated: bool = False,
) -> None:
    """Enforce EC-9: prediction weights and imputed/unavailable SEs cannot enter marginal MR."""
    if parameter_kind == ParameterKind.PREDICTION_WEIGHT:
        raise ParameterEligibilityError(
            "EC-9 violation: PREDICTION_WEIGHT cannot be interpreted as a marginal eQTL effect for MR, "
            "even when an SE is recorded."
        )
    if parameter_kind not in (ParameterKind.MARGINAL_EFFECT, ParameterKind.CONDITIONAL_EFFECT):
        raise ParameterEligibilityError(
            f"EC-9 violation: parameter_kind={parameter_kind.value!r} is ineligible for MR."
        )
    if uncertainty_origin in (UncertaintyOrigin.IMPUTED, UncertaintyOrigin.UNAVAILABLE):
        raise ParameterEligibilityError(
            f"EC-9 violation: uncertainty_origin={uncertainty_origin.value!r} cannot be used as empirical SE."
        )
    if uncertainty_origin == UncertaintyOrigin.APPROXIMATED and not allow_approximated:
        raise ParameterEligibilityError(
            "EC-9 violation: APPROXIMATED uncertainty rejected by default policy."
        )


# ---------------------------------------------------------------------------
# EC-10: Execution Witness Architecture
# ---------------------------------------------------------------------------
class ExecutionStage(str, Enum):
    DECLARED = "DECLARED"
    AVAILABLE = "AVAILABLE"
    IMPORTED = "IMPORTED"
    RESOLVED = "RESOLVED"
    DISPATCHED = "DISPATCHED"
    EXECUTED = "EXECUTED"
    VALIDATED = "VALIDATED"
    REFERENCE_COMPARED = "REFERENCE_COMPARED"


@dataclass(frozen=True)
class ExecutionWitness:
    """Cryptographic witness proving which backend implementation actually executed (EC-10)."""

    operation_id: str
    requested_backend: str
    implementation: str
    version: str
    stage: ExecutionStage
    fallback_used: bool
    input_digest: str
    output_digest: str = ""
    validation: str = "PASSED"

    @classmethod
    def create(
        cls,
        *,
        operation_id: str,
        requested_backend: str,
        implementation: str,
        version: str,
        stage: ExecutionStage = ExecutionStage.EXECUTED,
        fallback_used: bool = False,
        input_payload: Any = None,
        output_payload: Any = None,
        validation: str = "PASSED",
    ) -> "ExecutionWitness":
        in_raw = json.dumps(input_payload, sort_keys=True, default=str).encode("utf-8")
        out_raw = json.dumps(output_payload, sort_keys=True, default=str).encode("utf-8")
        return cls(
            operation_id=operation_id,
            requested_backend=requested_backend,
            implementation=implementation,
            version=version,
            stage=stage,
            fallback_used=fallback_used,
            input_digest="sha256:" + hashlib.sha256(in_raw).hexdigest()[:16],
            output_digest="sha256:" + hashlib.sha256(out_raw).hexdigest()[:16],
            validation=validation,
        )

    @property
    def proves_backend_execution(self) -> bool:
        return (
            self.stage in (ExecutionStage.EXECUTED, ExecutionStage.VALIDATED, ExecutionStage.REFERENCE_COMPARED)
            and not self.fallback_used
        )


def summarize_backend_utilization(witnesses: Sequence[ExecutionWitness]) -> dict[str, int]:
    """Summarize verified executed operations per backend (Installed != Executed)."""
    counts: dict[str, int] = {}
    for w in witnesses:
        if w.proves_backend_execution:
            if w.requested_backend in counts:
                counts[w.requested_backend] += 1
            else:
                counts[w.requested_backend] = 1
    return counts


# ---------------------------------------------------------------------------
# EC-12: Precision Budgets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrecisionCertificate:
    """Tracks numeric dtype history and boundary stability (EC-12)."""

    source_dtype: str
    storage_dtype: str
    computation_dtype: str
    accumulation_dtype: str
    lossy_transformations: tuple[str, ...]
    estimated_numeric_error: float
    threshold: float
    observed_value: float
    status: str

    @classmethod
    def evaluate(
        cls,
        *,
        observed_value: float,
        threshold: float,
        source_dtype: str = "float64",
        storage_dtype: str = "float64",
        computation_dtype: str = "float64",
        accumulation_dtype: str = "float64",
        lossy_transformations: Sequence[str] = (),
    ) -> "PrecisionCertificate":
        eps = 1e-6 if ("float32" in (storage_dtype, computation_dtype) or lossy_transformations) else 1e-12
        proximity = abs(observed_value - threshold)
        status = "DECISION_NUMERICALLY_UNSTABLE" if proximity <= 10.0 * eps else "STABLE"
        return cls(
            source_dtype=source_dtype,
            storage_dtype=storage_dtype,
            computation_dtype=computation_dtype,
            accumulation_dtype=accumulation_dtype,
            lossy_transformations=tuple(lossy_transformations),
            estimated_numeric_error=eps,
            threshold=threshold,
            observed_value=observed_value,
            status=status,
        )


# ---------------------------------------------------------------------------
# EC-14: Independent Verification & Calibration Scope Certificates
# ---------------------------------------------------------------------------
class ValidationLevel(str, Enum):
    IMPLEMENTED = "implemented"
    UNIT_TESTED = "unit_tested"
    PROPERTY_TESTED = "property_tested"
    REFERENCE_COMPARED = "reference_compared"
    SIMULATION_CALIBRATED = "simulation_calibrated"
    EXTERNALLY_REPRODUCED = "externally_reproduced"


@dataclass(frozen=True)
class CalibrationScopeCertificate:
    """Qualified calibration scope record; forbids unrestricted 'CERTIFIED' status (EC-14)."""

    method: str
    calibration_status: str
    validation_levels: tuple[ValidationLevel, ...]
    registered_scenarios: int
    completed_scenarios: int
    failed_scenarios: int
    limitations: tuple[str, ...]
    independent_reproduction: str = "NOT_RUN"

    def __post_init__(self) -> None:
        if self.calibration_status.strip().upper() == "CERTIFIED":
            raise ValueError(
                "EC-14 violation: unrestricted 'CERTIFIED' status is forbidden; use a qualified scope description."
            )


# ---------------------------------------------------------------------------
# ScientificResultV2 Envelope (§4.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScientificResultV2:
    """Unified ENTER-SCA Scientific Result Envelope 2.0."""

    result_id: str
    estimand: str
    estimate: Lifted[float]
    uncertainty_origin: UncertaintyOrigin
    availability: ScientificAvailabilityState
    provenance: ExecutionWitness
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    evidence_ceiling: str = "ASSOCIATION_ONLY"
    open_obligations: tuple[str, ...] = ()
    precision: PrecisionCertificate | None = None
    calibration: CalibrationScopeCertificate | None = None


# ---------------------------------------------------------------------------
# EC-4: Study Manifest Schema Validation
# ---------------------------------------------------------------------------
ALLOWED_CACHE_ORIGINS = frozenset({"EMPIRICAL_CACHE_VERIFIED", "UNVERIFIED_CACHE", "NO_CACHE"})
ALLOWED_REPLICATION_STATUSES = frozenset({"STAGED", "FETCH_FAILED", "NOT_STAGED", "SCORED"})


def validate_study_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Validate a study manifest against EC-4 provenance requirements.

    Returns a list of violation strings (empty means valid).
    """
    errors: list[str] = []
    required_keys = (
        "study_id",
        "bar_increment",
        "input_hashes",
        "repository_commits",
        "cache_origin",
        "statistic_backends",
        "replication_status",
    )
    for k in required_keys:
        if k not in manifest:
            errors.append(f"Missing required manifest field: {k}")

    if manifest.get("bar_increment") != 0:
        errors.append(f"BAR_INCREMENT must be 0, got {manifest.get('bar_increment')!r}")

    cache_origin = manifest.get("cache_origin")
    if cache_origin is not None and cache_origin not in ALLOWED_CACHE_ORIGINS:
        errors.append(f"Invalid cache_origin: {cache_origin!r}")

    rep_status = manifest.get("replication_status")
    if isinstance(rep_status, str):
        base_rep = rep_status.split("(", 1)[0]
        if base_rep not in ALLOWED_REPLICATION_STATUSES:
            errors.append(f"Invalid replication_status: {rep_status!r}")
    elif rep_status is not None:
        errors.append("replication_status must be a string")

    backends = manifest.get("statistic_backends")
    if not isinstance(backends, Mapping) or len(backends) == 0:
        errors.append("statistic_backends must be a non-empty mapping recording backend per statistic")
    else:
        for stat_name, rec in backends.items():
            if not isinstance(rec, Mapping) or not rec.get("backend") or not rec.get("implementation"):
                errors.append(f"Unrecorded backend/implementation for statistic: {stat_name}")

    return errors

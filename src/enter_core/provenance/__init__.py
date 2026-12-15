"""Universal empirical provenance and execution-mode contracts (enter-core v1.1.0)."""

from enter_core.provenance.execution import (
    EXECUTION_POLICIES,
    ExecutionMode,
    ExecutionPolicy,
    ExecutionPolicyViolation,
    check_execution_allowed,
    get_execution_policy,
)
from enter_core.provenance.origin import (
    EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE,
    SCIENTIFIC_SUCCESS_DOES_NOT_REQUIRE_POSITIVE_FINDINGS,
    SILENT_SCIENTIFIC_BACKEND_SUBSTITUTION,
    SYNTHETIC_MEASUREMENTS_IN_EMPIRICAL_RESULTS,
    EvidenceLineage,
    EvidenceOrigin,
    is_empirical_origin,
    is_empirical_promotable,
    propagate_origin,
)

__all__ = [
    "EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE",
    "EXECUTION_POLICIES",
    "SCIENTIFIC_SUCCESS_DOES_NOT_REQUIRE_POSITIVE_FINDINGS",
    "SILENT_SCIENTIFIC_BACKEND_SUBSTITUTION",
    "SYNTHETIC_MEASUREMENTS_IN_EMPIRICAL_RESULTS",
    "EvidenceLineage",
    "EvidenceOrigin",
    "ExecutionMode",
    "ExecutionPolicy",
    "ExecutionPolicyViolation",
    "check_execution_allowed",
    "get_execution_policy",
    "is_empirical_origin",
    "is_empirical_promotable",
    "propagate_origin",
]

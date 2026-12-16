"""ENTER-SIS 1.0 capability-based compatibility negotiation (EC-083, EC-084; ADR-019)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

from enter_core._version import (
    __evidence_schema_version__,
    __missingness_schema_version__,
    __numerical_policy_version__,
    __result_schema_version__,
    __sis_version__,
    __version__,
)
from enter_core.claims.registry import REGISTRY
from enter_core.types.result import FlagCode

SUPPORTED_METHODS: frozenset[str] = frozenset(
    {
        "types.lifted.v1",
        "types.pvalue.v1",
        "types.result.v1",
        "types.result.v2",
        "types.evidence.v2",
        "numerics.policy.v1",
        "numerics.logspace.v1",
        "numerics.solvers.v1",
        "combine.acat.logspace.v1",
        "combine.simes.v1",
        "combine.stouffer.v1",
        "coloc.hyprcoloc.v2",
        "coloc.pairwise.v2",
        "ld.alignment.v1",
        "ld.plink.compact.v2",
        "ld.kriging_discrepancy.v2",
        "meta.residualize.huber.v2",
        "meta.logo.v2",
        "meta.steiger.v2",
        "cross_ancestry.subspace.v2",
        "perturbation.signature.v2",
        "claims.register.v2",
        "provenance.origin.v1",
        "provenance.execution.v1",
        "types.quantities.v1",
        "registry.content_addressed.v1",
        "governance.cache.v1",
        "governance.five_gates.v1",
        "governance.reconcile.v1",
        "lint.sis101_116.v1",
        "lint.ent201_220.v1",
        "multiplicity.bh.v1",
        "mr.wald.first_order.v1",
        "mr.ivw.fixed.v1",
        "mr.ivw.mre.v1",
        "mr.steiger.directionality.v1",
        "provenance.backend_reporting.v1",
    }
)


@dataclass(frozen=True, slots=True)
class CoreCapabilities:
    """Machine-readable capability advertisement for downstream Enter packages."""

    version: str
    sis_version: str
    result_schema_version: str
    missingness_schema_version: str
    evidence_schema_version: str
    numerical_policy_version: str
    supported_methods: frozenset[str]
    supported_flags: frozenset[str]
    claim_registry_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "sis_version": self.sis_version,
            "result_schema_version": self.result_schema_version,
            "missingness_schema_version": self.missingness_schema_version,
            "evidence_schema_version": self.evidence_schema_version,
            "numerical_policy_version": self.numerical_policy_version,
            "supported_methods": sorted(self.supported_methods),
            "supported_flags": sorted(self.supported_flags),
            "claim_registry_digest": self.claim_registry_digest,
        }


def get_capabilities() -> CoreCapabilities:
    """Return the canonical CoreCapabilities snapshot for this enter-core installation."""
    return CoreCapabilities(
        version=__version__,
        sis_version=__sis_version__,
        result_schema_version=__result_schema_version__,
        missingness_schema_version=__missingness_schema_version__,
        evidence_schema_version=__evidence_schema_version__,
        numerical_policy_version=__numerical_policy_version__,
        supported_methods=SUPPORTED_METHODS,
        supported_flags=frozenset(fc.value for fc in FlagCode),
        claim_registry_digest=REGISTRY.registry_digest() if hasattr(REGISTRY, "registry_digest") else "uncomputed",
    )


def check_capabilities(required: Collection[str]) -> tuple[bool, tuple[str, ...]]:
    """Verify whether all *required* capability identifiers are supported."""
    caps = get_capabilities()
    missing = tuple(sorted(req for req in required if req not in caps.supported_methods))
    return (len(missing) == 0), missing


class CapabilityNegotiationError(RuntimeError):
    """Raised when a required scientific capability or backend is unavailable."""


@dataclass(frozen=True, slots=True)
class BackendExecutionRecord:
    """Explicit backend execution provenance replacing silent fallback wrappers."""

    requested_backend: str
    executed_backend: str
    backend_version: str
    fallback_used: bool
    equivalence_verified: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "requested_backend": self.requested_backend,
            "executed_backend": self.executed_backend,
            "backend_version": self.backend_version,
            "fallback_used": self.fallback_used,
            "equivalence_verified": self.equivalence_verified,
        }


def require_capability(
    capability: str,
    *,
    requested_backend: str = "enter-core",
    allow_fallback: bool = False,
) -> BackendExecutionRecord:
    """Verify *capability* is advertised by this enter-core installation without silent fallback."""
    caps = get_capabilities()
    if capability not in caps.supported_methods:
        if not allow_fallback:
            raise CapabilityNegotiationError(
                f"Required capability {capability!r} is not supported by {requested_backend} "
                f"v{caps.version} (silent backend substitution is forbidden)."
            )
        return BackendExecutionRecord(
            requested_backend=requested_backend,
            executed_backend="authorized_fallback",
            backend_version=caps.version,
            fallback_used=True,
            equivalence_verified=False,
        )
    return BackendExecutionRecord(
        requested_backend=requested_backend,
        executed_backend=f"enter_core::{capability}",
        backend_version=caps.version,
        fallback_used=False,
        equivalence_verified=True,
    )

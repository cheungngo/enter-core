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

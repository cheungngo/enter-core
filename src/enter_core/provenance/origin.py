"""Universal empirical provenance and transitive EvidenceOrigin tracking (enter-core v1.1.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Final, Iterable, Mapping

# Standing ecosystem invariants (097DvBxA-D audit)
EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE: Final[bool] = True
SYNTHETIC_MEASUREMENTS_IN_EMPIRICAL_RESULTS: Final[str] = "FORBIDDEN"
SILENT_SCIENTIFIC_BACKEND_SUBSTITUTION: Final[str] = "FORBIDDEN"
SCIENTIFIC_SUCCESS_DOES_NOT_REQUIRE_POSITIVE_FINDINGS: Final[bool] = True


class EvidenceOrigin(str, Enum):
    """Canonical origin classification for every scientific input and result."""

    EMPIRICAL_RAW = "EMPIRICAL_RAW"
    EMPIRICAL_DERIVED = "EMPIRICAL_DERIVED"
    EMPIRICAL_CACHE_VERIFIED = "EMPIRICAL_CACHE_VERIFIED"

    EXTERNAL_REFERENCE = "EXTERNAL_REFERENCE"
    CURATED_BENCHMARK = "CURATED_BENCHMARK"

    SIMULATED = "SIMULATED"
    SYNTHETIC = "SYNTHETIC"
    HYBRID = "HYBRID"

    UNVERIFIED_CACHE = "UNVERIFIED_CACHE"
    UNKNOWN = "UNKNOWN"


_EMPIRICAL_ORIGINS: frozenset[EvidenceOrigin] = frozenset(
    {
        EvidenceOrigin.EMPIRICAL_RAW,
        EvidenceOrigin.EMPIRICAL_DERIVED,
        EvidenceOrigin.EMPIRICAL_CACHE_VERIFIED,
    }
)

_SYNTHETIC_OR_BENCHMARK_ORIGINS: frozenset[EvidenceOrigin] = frozenset(
    {
        EvidenceOrigin.SIMULATED,
        EvidenceOrigin.SYNTHETIC,
        EvidenceOrigin.CURATED_BENCHMARK,
        EvidenceOrigin.HYBRID,
    }
)


def is_empirical_origin(origin: EvidenceOrigin) -> bool:
    """Return True iff *origin* represents pure verified empirical lineage."""
    return origin in _EMPIRICAL_ORIGINS


def is_empirical_promotable(origin: EvidenceOrigin) -> bool:
    """Enforce EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE."""
    return origin in _EMPIRICAL_ORIGINS


def propagate_origin(*origins: EvidenceOrigin) -> EvidenceOrigin:
    """Transitively combine upstream EvidenceOrigin values into a derived origin.

    Rules:
    - Any mixture of empirical + simulated/synthetic/benchmark -> HYBRID.
    - Pure empirical (+ optional EXTERNAL_REFERENCE) -> EMPIRICAL_DERIVED.
    - Pure SIMULATED -> SIMULATED; pure SYNTHETIC -> SYNTHETIC; mixed -> SYNTHETIC.
    - Empirical + UNVERIFIED_CACHE or UNKNOWN -> UNVERIFIED_CACHE / UNKNOWN.
    - Empty input -> UNKNOWN.
    """
    if not origins:
        return EvidenceOrigin.UNKNOWN

    unique = set(origins)
    has_emp = bool(unique & _EMPIRICAL_ORIGINS)
    has_synth_or_bench = bool(unique & _SYNTHETIC_OR_BENCHMARK_ORIGINS)
    has_unknown = EvidenceOrigin.UNKNOWN in unique
    has_unverified = EvidenceOrigin.UNVERIFIED_CACHE in unique

    if EvidenceOrigin.HYBRID in unique:
        return EvidenceOrigin.HYBRID

    if has_emp and has_synth_or_bench:
        return EvidenceOrigin.HYBRID

    if has_synth_or_bench:
        if unique <= {EvidenceOrigin.SIMULATED, EvidenceOrigin.EXTERNAL_REFERENCE}:
            return EvidenceOrigin.SIMULATED
        if unique <= {EvidenceOrigin.CURATED_BENCHMARK, EvidenceOrigin.EXTERNAL_REFERENCE}:
            return EvidenceOrigin.CURATED_BENCHMARK
        if unique <= {EvidenceOrigin.SYNTHETIC, EvidenceOrigin.EXTERNAL_REFERENCE}:
            return EvidenceOrigin.SYNTHETIC
        return EvidenceOrigin.HYBRID

    if has_unknown:
        return EvidenceOrigin.UNKNOWN

    if has_unverified:
        return EvidenceOrigin.UNVERIFIED_CACHE

    if has_emp:
        return EvidenceOrigin.EMPIRICAL_DERIVED

    if unique == {EvidenceOrigin.EXTERNAL_REFERENCE}:
        return EvidenceOrigin.EXTERNAL_REFERENCE

    return EvidenceOrigin.UNKNOWN


@dataclass(frozen=True, slots=True)
class EvidenceLineage:
    """Immutable transitive provenance record attached to scientific results."""

    origin: EvidenceOrigin
    source_ids: tuple[str, ...] = ()
    source_hashes: tuple[str, ...] = ()
    method_id: str = ""
    method_version: str = ""
    backend_id: str = ""
    design_hash: str = ""
    upstream_result_ids: tuple[str, ...] = ()
    flags: frozenset[str] = field(default_factory=frozenset)

    @property
    def empirical_promotable(self) -> bool:
        return is_empirical_promotable(self.origin)

    def combine(
        self,
        others: Iterable["EvidenceLineage"],
        *,
        method_id: str,
        method_version: str = "",
        backend_id: str = "",
        design_hash: str = "",
        extra_flags: Iterable[str] = (),
    ) -> "EvidenceLineage":
        """Derive a child EvidenceLineage by transitively propagating upstream origins."""
        all_items = [self, *others]
        merged_origin = propagate_origin(*(item.origin for item in all_items))
        src_ids: list[str] = []
        src_hashes: list[str] = []
        upstream_ids: list[str] = []
        flags: set[str] = set(extra_flags)
        for item in all_items:
            for sid in item.source_ids:
                if sid not in src_ids:
                    src_ids.append(sid)
            for sh in item.source_hashes:
                if sh not in src_hashes:
                    src_hashes.append(sh)
            for uid in item.upstream_result_ids:
                if uid not in upstream_ids:
                    upstream_ids.append(uid)
            flags.update(item.flags)
        if merged_origin in _SYNTHETIC_OR_BENCHMARK_ORIGINS:
            flags.add("NON_EMPIRICAL_LINEAGE")
        return EvidenceLineage(
            origin=merged_origin,
            source_ids=tuple(src_ids),
            source_hashes=tuple(src_hashes),
            method_id=method_id,
            method_version=method_version,
            backend_id=backend_id,
            design_hash=design_hash or self.design_hash,
            upstream_result_ids=tuple(upstream_ids),
            flags=frozenset(flags),
        )

    def to_dict(self) -> Mapping[str, object]:
        return {
            "origin": self.origin.value,
            "empirical_promotable": self.empirical_promotable,
            "source_ids": list(self.source_ids),
            "source_hashes": list(self.source_hashes),
            "method_id": self.method_id,
            "method_version": self.method_version,
            "backend_id": self.backend_id,
            "design_hash": self.design_hash,
            "upstream_result_ids": list(self.upstream_result_ids),
            "flags": sorted(self.flags),
        }

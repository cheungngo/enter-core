"""Content-addressed cache integrity replacing count-only reuse (enter-core v1.1.0)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class CacheVerificationState(str, Enum):
    """Explicit cache verification outcomes replacing unsafe count-only matching."""

    CACHE_HIT_EXACT = "CACHE_HIT_EXACT"
    CACHE_HIT_EQUIVALENT = "CACHE_HIT_EQUIVALENT"
    CACHE_MIGRATED_VERIFIED = "CACHE_MIGRATED_VERIFIED"
    CACHE_REJECTED_INPUT_CHANGED = "CACHE_REJECTED_INPUT_CHANGED"
    CACHE_REJECTED_METHOD_CHANGED = "CACHE_REJECTED_METHOD_CHANGED"
    CACHE_REJECTED_ORDER_CHANGED = "CACHE_REJECTED_ORDER_CHANGED"
    CACHE_UNVERIFIABLE = "CACHE_UNVERIFIABLE"


@dataclass(frozen=True, slots=True)
class CacheManifest:
    """Full content-addressed cache key components."""

    input_data_digest: str
    ordered_variant_digest: str
    allele_orientation_digest: str
    ld_matrix_digest: str
    numerical_policy_digest: str
    method_version: str
    software_environment_digest: str
    scientific_design_digest: str

    def cache_key(self) -> str:
        payload = {
            "input_data_digest": self.input_data_digest,
            "ordered_variant_digest": self.ordered_variant_digest,
            "allele_orientation_digest": self.allele_orientation_digest,
            "ld_matrix_digest": self.ld_matrix_digest,
            "numerical_policy_digest": self.numerical_policy_digest,
            "method_version": self.method_version,
            "software_environment_digest": self.software_environment_digest,
            "scientific_design_digest": self.scientific_design_digest,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def digest_ordered_variants(variant_ids: Sequence[str]) -> str:
    """Compute an order-sensitive SHA-256 digest of variant identifiers."""
    raw = "\n".join(str(v) for v in variant_ids).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_cache_key(
    *,
    input_data_digest: str,
    ordered_variant_ids: Sequence[str],
    allele_orientation_digest: str,
    ld_matrix_digest: str,
    numerical_policy_digest: str,
    method_version: str,
    software_environment_digest: str,
    scientific_design_digest: str,
) -> tuple[str, CacheManifest]:
    """Build a content-addressed CacheManifest and its SHA-256 cache_key."""
    manifest = CacheManifest(
        input_data_digest=input_data_digest,
        ordered_variant_digest=digest_ordered_variants(ordered_variant_ids),
        allele_orientation_digest=allele_orientation_digest,
        ld_matrix_digest=ld_matrix_digest,
        numerical_policy_digest=numerical_policy_digest,
        method_version=method_version,
        software_environment_digest=software_environment_digest,
        scientific_design_digest=scientific_design_digest,
    )
    return manifest.cache_key(), manifest


def verify_cache_entry(
    cached: CacheManifest | Mapping[str, object] | None,
    expected: CacheManifest,
) -> CacheVerificationState:
    """Verify a cached artifact against *expected* before permitting reuse.

    Count-only caches (e.g., ``{"n_snps": 517}`` without digests) are rejected as
    ``CACHE_UNVERIFIABLE``.
    """
    if cached is None:
        return CacheVerificationState.CACHE_UNVERIFIABLE
    if isinstance(cached, Mapping):
        required = (
            "input_data_digest",
            "ordered_variant_digest",
            "allele_orientation_digest",
            "ld_matrix_digest",
            "numerical_policy_digest",
            "method_version",
            "software_environment_digest",
            "scientific_design_digest",
        )
        if not all(k in cached and cached[k] for k in required):
            return CacheVerificationState.CACHE_UNVERIFIABLE
        cached = CacheManifest(**{k: str(cached[k]) for k in required})

    if cached.cache_key() == expected.cache_key():
        return CacheVerificationState.CACHE_HIT_EXACT
    if cached.ordered_variant_digest != expected.ordered_variant_digest:
        return CacheVerificationState.CACHE_REJECTED_ORDER_CHANGED
    if (
        cached.method_version != expected.method_version
        or cached.numerical_policy_digest != expected.numerical_policy_digest
        or cached.scientific_design_digest != expected.scientific_design_digest
    ):
        return CacheVerificationState.CACHE_REJECTED_METHOD_CHANGED
    if (
        cached.input_data_digest != expected.input_data_digest
        or cached.allele_orientation_digest != expected.allele_orientation_digest
        or cached.ld_matrix_digest != expected.ld_matrix_digest
    ):
        return CacheVerificationState.CACHE_REJECTED_INPUT_CHANGED
    return CacheVerificationState.CACHE_HIT_EQUIVALENT


class CacheLayer(str, Enum):
    """Layered scientific cache architecture (CORE-05)."""

    L0_SOURCE = "L0_SOURCE"
    L1_PARSED = "L1_PARSED"
    L2_HARMONIZED = "L2_HARMONIZED"
    L3_STATISTICAL = "L3_STATISTICAL"
    L4_ADJUDICATION = "L4_ADJUDICATION"
    L5_PRESENTATION = "L5_PRESENTATION"


class CacheEntryStatus(str, Enum):
    """Explicit cache entry validity status preventing failed downloads from caching."""

    VALID = "VALID"
    FAILED_DOWNLOAD = "FAILED_DOWNLOAD"
    PARTIAL = "PARTIAL"
    STALE = "STALE"


@dataclass(frozen=True, slots=True)
class ScientificCacheKey:
    """Content-addressed cache key SHA256(D || C || M || P || V) (CORE-05)."""

    data_digest: str
    config_digest: str
    method_digest: str
    policy_digest: str
    version_digest: str
    layer: CacheLayer = CacheLayer.L3_STATISTICAL

    def key_digest(self) -> str:
        payload = {
            "D": self.data_digest,
            "C": self.config_digest,
            "M": self.method_digest,
            "P": self.policy_digest,
            "V": self.version_digest,
            "layer": self.layer.value,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(raw).hexdigest()


def verify_cache_eligibility(
    *,
    stored_key: ScientificCacheKey,
    requested_key: ScientificCacheKey,
    entry_status: CacheEntryStatus,
) -> tuple[bool, str]:
    """Reject failed/partial downloads and mismatched content keys (E103-03)."""
    if entry_status is CacheEntryStatus.FAILED_DOWNLOAD:
        return False, "FAILED_DOWNLOAD_NOT_CACHEABLE"
    if entry_status is CacheEntryStatus.PARTIAL:
        return False, "PARTIAL_CACHE_REQUIRES_RETRY"
    if entry_status is CacheEntryStatus.STALE:
        return False, "STALE_CACHE_INVALIDATED"
    if stored_key.key_digest() != requested_key.key_digest():
        return False, "CACHE_KEY_MISMATCH_INPUT_OR_POLICY_CHANGED"
    return True, "CACHE_HIT_VERIFIED"

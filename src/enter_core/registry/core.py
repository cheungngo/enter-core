"""Immutable, versioned, content-addressed scientific registries (enter-core v1.1.0)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_registry_digest(payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over canonicalized registry content."""
    clean = {k: v for k, v in payload.items() if k != "content_sha256"}
    return hashlib.sha256(_canonical_json(clean).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ScientificRegistry:
    """Content-addressed scientific registry for anchors, variants, gene sets, or interventions."""

    registry_id: str
    version: str
    kind: str
    entries: Mapping[str, Mapping[str, Any]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    genome_build: str = ""
    frozen: bool = True
    content_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.registry_id or not self.version:
            raise ValueError("ScientificRegistry requires non-empty registry_id and version.")
        computed = self.compute_digest()
        if self.content_sha256 and self.content_sha256 != computed:
            raise ValueError(
                f"Registry digest mismatch for {self.registry_id}@{self.version}: "
                f"declared={self.content_sha256[:12]} computed={computed[:12]}"
            )
        if not self.content_sha256:
            object.__setattr__(self, "content_sha256", computed)

    def compute_digest(self) -> str:
        payload = {
            "registry_id": self.registry_id,
            "version": self.version,
            "kind": self.kind,
            "genome_build": self.genome_build,
            "frozen": self.frozen,
            "metadata": dict(self.metadata),
            "entries": {k: dict(v) for k, v in sorted(self.entries.items())},
        }
        return compute_registry_digest(payload)

    @property
    def n_entries(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_id": self.registry_id,
            "version": self.version,
            "kind": self.kind,
            "genome_build": self.genome_build,
            "frozen": self.frozen,
            "n_entries": self.n_entries,
            "metadata": dict(self.metadata),
            "entries": {k: dict(v) for k, v in sorted(self.entries.items())},
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScientificRegistry":
        return cls(
            registry_id=str(data["registry_id"]),
            version=str(data["version"]),
            kind=str(data.get("kind", "generic")),
            entries=dict(data.get("entries", {})),
            metadata=dict(data.get("metadata", {})),
            genome_build=str(data.get("genome_build", "")),
            frozen=bool(data.get("frozen", True)),
            content_sha256=str(data.get("content_sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class RegistryDiff:
    """Structured comparison between two scientific registries."""

    registry_a: str
    registry_b: str
    identical: bool
    added_keys: tuple[str, ...]
    removed_keys: tuple[str, ...]
    modified_keys: tuple[str, ...]
    sign_flips: tuple[str, ...]
    digest_a: str
    digest_b: str


def freeze_registry(
    registry_id: str,
    version: str,
    entries: Mapping[str, Mapping[str, Any]],
    *,
    kind: str = "anchors",
    genome_build: str = "GRCh37",
    metadata: Mapping[str, Any] | None = None,
) -> ScientificRegistry:
    """Create an immutable, SHA-256 content-addressed ScientificRegistry."""
    return ScientificRegistry(
        registry_id=registry_id,
        version=version,
        kind=kind,
        entries=entries,
        metadata=dict(metadata or {}),
        genome_build=genome_build,
        frozen=True,
    )


def validate_registry(reg: ScientificRegistry, *, expected_digest: str | None = None) -> tuple[bool, list[str]]:
    """Validate structural integrity, finite numeric fields, and optional expected SHA-256 digest."""
    errors: list[str] = []
    if reg.n_entries == 0:
        errors.append("Registry has zero entries.")
    recomputed = reg.compute_digest()
    if reg.content_sha256 != recomputed:
        errors.append(f"Content digest mismatch: {reg.content_sha256} != {recomputed}")
    if expected_digest is not None and reg.content_sha256 != expected_digest:
        errors.append(f"Expected digest {expected_digest} != actual {reg.content_sha256}")
    return (len(errors) == 0, errors)


def diff_registries(a: ScientificRegistry, b: ScientificRegistry) -> RegistryDiff:
    """Compare two registries on membership, values, and sign flips."""
    keys_a = set(a.entries.keys())
    keys_b = set(b.entries.keys())
    added = tuple(sorted(keys_b - keys_a))
    removed = tuple(sorted(keys_a - keys_b))
    modified: list[str] = []
    sign_flips: list[str] = []
    for k in sorted(keys_a & keys_b):
        ea = a.entries[k]
        eb = b.entries[k]
        if ea != eb:
            modified.append(k)
            for field_name in set(ea.keys()) & set(eb.keys()):
                va, vb = ea[field_name], eb[field_name]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    if va != 0 and vb != 0 and (va > 0) != (vb > 0):
                        sign_flips.append(f"{k}.{field_name}")
    identical = (a.content_sha256 == b.content_sha256) and not added and not removed and not modified
    return RegistryDiff(
        registry_a=f"{a.registry_id}@{a.version}",
        registry_b=f"{b.registry_id}@{b.version}",
        identical=identical,
        added_keys=added,
        removed_keys=removed,
        modified_keys=tuple(modified),
        sign_flips=tuple(sign_flips),
        digest_a=a.content_sha256,
        digest_b=b.content_sha256,
    )


def load_registry_file(path: str | Path) -> ScientificRegistry:
    """Load a ScientificRegistry from JSON (or YAML when PyYAML is installed)."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    return ScientificRegistry.from_dict(data)


def composition_sha256(components: Sequence[str]) -> str:
    """Compute a deterministic composition hash for a multi-component intervention."""
    canonical = sorted({str(c).strip().lower() for c in components if str(c).strip()})
    if not canonical:
        raise ValueError("Intervention must contain at least one non-empty component.")
    return hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()

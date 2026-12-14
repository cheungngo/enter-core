"""Result envelopes (v1 & v2), deep immutability, typed flags, provenance DAGs, and experimental isolation.

Implements ADR-005, ADR-008, ADR-018, ADR-021, NineSheet-A documentary rubric, and
I-B-G-Cert-A / Oai279-A idempotent transitive monotonic taint chaining.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Generic, Mapping, TypeVar

import numpy as np

from enter_core._version import __result_schema_version__, __version__

T = TypeVar("T")


def _freeze_value(obj: Any) -> Any:
    """Recursively freeze mutable containers and NumPy arrays for deep result immutability (EC-030)."""
    if isinstance(obj, MappingProxyType):
        return obj
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze_value(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze_value(v) for v in obj)
    if isinstance(obj, tuple):
        return tuple(_freeze_value(v) for v in obj)
    if isinstance(obj, set):
        return frozenset(_freeze_value(v) for v in obj)
    if isinstance(obj, np.ndarray):
        arr = np.array(obj, copy=True)
        arr.setflags(write=False)
        return arr
    return obj


def _to_jsonable(obj: Any) -> Any:
    """Convert frozen values, dataclasses, enums, and NumPy arrays into canonical JSON structures."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (Mapping, MappingProxyType)):
        return {str(k): _to_jsonable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_jsonable(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if is_dataclass(obj):
        return {
            f: _to_jsonable(getattr(obj, f))
            for f in getattr(obj, "__dataclass_fields__", ())
        }
    return str(obj)


class ExperimentalWarning(UserWarning):
    """Issued by functions in enter_core.experimental."""


class ResultStatus(str, Enum):
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    NOT_EVALUATED = "NOT_EVALUATED"


class NumericalStatus(str, Enum):
    STABLE = "STABLE"
    REGULARIZED = "REGULARIZED"
    ILL_CONDITIONED = "ILL_CONDITIONED"
    NONCONVERGED = "NONCONVERGED"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"


class UncertaintyStatus(str, Enum):
    DESCRIPTIVE = "DESCRIPTIVE"
    ESTIMATED = "ESTIMATED"
    INFERENCE_AVAILABLE = "INFERENCE_AVAILABLE"
    INFERENCE_UNAVAILABLE = "INFERENCE_UNAVAILABLE"
    ASSUMPTIONS_UNVERIFIED = "ASSUMPTIONS_UNVERIFIED"


class ValidationStatus(str, Enum):
    IMPLEMENTED = "IMPLEMENTED"
    PROPERTY_TESTED = "PROPERTY_TESTED"
    REFERENCE_VERIFIED = "REFERENCE_VERIFIED"
    SIMULATION_CALIBRATED = "SIMULATION_CALIBRATED"
    EXTERNALLY_REPRODUCED = "EXTERNALLY_REPRODUCED"
    EXPERIMENTAL = "EXPERIMENTAL"


class StatisticalScope(str, Enum):
    NUMERICAL_DIAGNOSTIC = "NUMERICAL_DIAGNOSTIC"
    ASSOCIATION = "ASSOCIATION"
    CONDITIONAL_ASSOCIATION = "CONDITIONAL_ASSOCIATION"
    COLOCALIZATION = "COLOCALIZATION"
    HETEROGENEITY = "HETEROGENEITY"
    SENSITIVITY_ANALYSIS = "SENSITIVITY_ANALYSIS"
    COMPUTATIONAL_SIGNATURE = "COMPUTATIONAL_SIGNATURE"


class FlagCode(str, Enum):
    """Typed diagnostic and numerical-conditioning flags."""

    PSD_PROJECTED = "PSD_PROJECTED"
    SPECTRAL_PAVED = "SPECTRAL_PAVED"
    SINGULARITY_GUARD_TRIGGERED = "SINGULARITY_GUARD_TRIGGERED"
    UNBOUNDED_SIGMA = "UNBOUNDED_SIGMA"
    ACAT_FALLBACK = "ACAT_FALLBACK"
    HIGH_P_CAPPED = "HIGH_P_CAPPED"
    ILL_CONDITIONED_V = "ILL_CONDITIONED_V"
    CR2_ILL_CONDITIONED = "CR2_ILL_CONDITIONED"
    SMALL_SAMPLE_FLOOR = "SMALL_SAMPLE_FLOOR"
    INDEFINITE_LD = "INDEFINITE_LD"
    INDEFINITE_QUADRATIC_OBSTRUCTION = "INDEFINITE_QUADRATIC_OBSTRUCTION"
    LOW_SIMPLEX_ISOTROPY = "LOW_SIMPLEX_ISOTROPY"
    DELETION_TRACE_LOW_COVERAGE = "DELETION_TRACE_LOW_COVERAGE"
    LOW_REWIRE_ACCEPTANCE = "LOW_REWIRE_ACCEPTANCE"
    PALINDROMIC_DROPPED = "PALINDROMIC_DROPPED"
    CONSERVATIVE_ARBITRARY_DEP = "CONSERVATIVE_ARBITRARY_DEP"
    LANDMARK_ONLY = "LANDMARK_ONLY"
    INFERRED_GENES_INCLUDED = "INFERRED_GENES_INCLUDED"
    HELLINGER_INSTABILITY = "HELLINGER_INSTABILITY"
    HS_OP_GAP_WARNING = "HS_OP_GAP_WARNING"
    UPSTREAM_TAINT_PROPAGATED = "UPSTREAM_TAINT_PROPAGATED"
    SEQUENTIAL_STOPPED_EARLY = "SEQUENTIAL_STOPPED_EARLY"
    SPECTRAL_OUTSIDE_PASSBAND = "SPECTRAL_OUTSIDE_PASSBAND"
    SIGN_CANCELLATION_DETECTED = "SIGN_CANCELLATION_DETECTED"
    MOMENT_QUOTIENT_OUTLIER = "MOMENT_QUOTIENT_OUTLIER"
    CUTOFF_UNSTABLE = "CUTOFF_UNSTABLE"
    SEESAW_UNDERPOWERED = "SEESAW_UNDERPOWERED"
    # Expanded v1.0.0 canonical flags (EC-001, EC-002, EC-003, EC-011, EC-018)
    HYPRCOLOC_MISSING = "HYPRCOLOC_MISSING"
    HYPRCOLOC_APPROXIMATE = "HYPRCOLOC_APPROXIMATE"
    INVALID_PRIOR = "INVALID_PRIOR"
    INSUFFICIENT_VARIANTS = "INSUFFICIENT_VARIANTS"
    ROBUST_NONCONVERGED = "ROBUST_NONCONVERGED"
    DEGENERATE_SCALE = "DEGENERATE_SCALE"
    LD_REGULARIZED = "LD_REGULARIZED"
    ALLELE_UNRESOLVED = "ALLELE_UNRESOLVED"
    BOUNDARY_EXCEEDED = "BOUNDARY_EXCEEDED"
    SCALE_MIXING_DETECTED = "SCALE_MIXING_DETECTED"
    APPROXIMATION_USED = "APPROXIMATION_USED"
    CANCELLATION_WARNING = "CANCELLATION_WARNING"


@dataclass(frozen=True, slots=True)
class Flag:
    """Deeply immutable typed flag with structured mapping detail."""

    code: FlagCode
    detail: Mapping[str, Any] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.code, FlagCode):
            raise TypeError(f"Expected FlagCode, got {type(self.code).__name__}")
        if isinstance(self.detail, str):
            raise TypeError("Flag.detail must be a structured Mapping[str, Any], not str.")
        if isinstance(self.detail, Mapping):
            frozen = _freeze_value(self.detail)
        else:
            frozen = _freeze_value(dict(self.detail))
        object.__setattr__(self, "detail", frozen)

    def canonical_key(self) -> str:
        payload = {"code": self.code.value, "detail": _to_jsonable(self.detail)}
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code.value, "detail": _to_jsonable(self.detail)}


@dataclass(frozen=True, slots=True)
class DocumentaryRubric:
    """NineSheet-A documentary rubric and non-transfer scope token."""

    method_id: str
    scope_code: str
    scope_statement: str
    non_transfer_statement: str

    @property
    def token(self) -> str:
        return non_transfer_token(self.method_id, self.scope_code)

    def to_dict(self) -> dict[str, str]:
        return {
            "method_id": self.method_id,
            "scope_code": self.scope_code,
            "token": self.token,
            "scope_statement": self.scope_statement,
            "non_transfer_statement": self.non_transfer_statement,
        }


def non_transfer_token(method_id: str, scope_code: str) -> str:
    """Canonical non-transfer token preventing scope over-claiming."""
    return f"NON_TRANSFER::{method_id}::{scope_code}"


@dataclass(frozen=True, slots=True)
class ProvenanceNode:
    """Single immutable node in a transitive scientific provenance DAG (ADR-018)."""

    node_id: str
    method_id: str
    implementation_version: str
    input_ids: tuple[str, ...]
    parameter_digest: str
    result_digest: str
    flags: tuple[Flag, ...]
    claim_id: str


@dataclass(frozen=True, slots=True)
class Provenance:
    """Deeply immutable machine-readable provenance attached to every Result."""

    claim_id: str
    function: str
    enter_core_version: str = __version__
    params: Mapping[str, Any] = ()  # type: ignore[assignment]
    seed_lineage: tuple[int, ...] | None = None
    input_digests: Mapping[str, str] = ()  # type: ignore[assignment]
    rubric: DocumentaryRubric | None = None
    upstream_nodes: tuple[ProvenanceNode, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.params, Mapping):
            p_frozen = _freeze_value(self.params)
        else:
            p_frozen = _freeze_value(dict(self.params))
        if isinstance(self.input_digests, Mapping):
            d_frozen = _freeze_value(self.input_digests)
        else:
            d_frozen = _freeze_value(dict(self.input_digests))
        object.__setattr__(self, "params", p_frozen)
        object.__setattr__(self, "input_digests", d_frozen)
        if self.seed_lineage is not None:
            object.__setattr__(self, "seed_lineage", tuple(int(x) for x in self.seed_lineage))
        object.__setattr__(self, "upstream_nodes", tuple(self.upstream_nodes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "function": self.function,
            "enter_core_version": self.enter_core_version,
            "params": _to_jsonable(self.params),
            "seed_lineage": list(self.seed_lineage) if self.seed_lineage is not None else None,
            "input_digests": _to_jsonable(self.input_digests),
            "rubric": self.rubric.to_dict() if self.rubric is not None else None,
            "upstream_nodes": [_to_jsonable(n) for n in self.upstream_nodes],
        }


@dataclass(frozen=True, slots=True)
class Result(Generic[T]):
    """Validated, deeply immutable result envelope for production enter_core functions."""

    value: T
    flags: tuple[Flag, ...]
    provenance: Provenance
    schema: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "flags", tuple(self.flags))
        if isinstance(self.value, (dict, list, set, np.ndarray)):
            object.__setattr__(self, "value", _freeze_value(self.value))

    def has_flag(self, code: FlagCode) -> bool:
        return any(f.code is code for f in self.flags)

    def scientific_digest(self) -> str:
        """Compute canonical SHA-256 scientific digest independent of operational metadata."""
        payload = {
            "schema": self.schema,
            "value": _to_jsonable(self.value),
            "flags": sorted(f.canonical_key() for f in self.flags),
            "claim_id": self.provenance.claim_id,
            "function": self.provenance.function,
            "params": _to_jsonable(self.provenance.params),
            "input_digests": _to_jsonable(self.provenance.input_digests),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "value": _to_jsonable(self.value),
            "flags": [f.to_dict() for f in self.flags],
            "provenance": self.provenance.to_dict(),
            "scientific_digest": self.scientific_digest(),
        }

    def to_provenance_node(self) -> ProvenanceNode:
        param_raw = json.dumps(_to_jsonable(self.provenance.params), sort_keys=True, separators=(",", ":"))
        p_dig = hashlib.sha256(param_raw.encode("utf-8")).hexdigest()
        r_dig = self.scientific_digest()
        node_id = hashlib.sha256(f"{self.provenance.claim_id}:{p_dig}:{r_dig}".encode("utf-8")).hexdigest()[:16]
        return ProvenanceNode(
            node_id=node_id,
            method_id=self.provenance.function,
            implementation_version=self.provenance.enter_core_version,
            input_ids=tuple(sorted(n.node_id for n in self.provenance.upstream_nodes)),
            parameter_digest=p_dig,
            result_digest=r_dig,
            flags=self.flags,
            claim_id=self.provenance.claim_id,
        )

    def with_upstream(self, *upstreams: Result[Any]) -> Result[T]:
        """Idempotent, order-invariant, transitive monotonic taint chaining (I-B-G-Cert-A / Oai279-A)."""
        seen_flag_keys: set[str] = {f.canonical_key() for f in self.flags}
        merged_flags: list[Flag] = list(self.flags)
        existing_claims = list(self.provenance.params.get("upstream_claims", ()))
        upstream_claims_set: set[str] = set(str(c) for c in existing_claims)
        node_map: dict[str, ProvenanceNode] = {n.node_id: n for n in self.provenance.upstream_nodes}
        propagated_count = 0

        for up in upstreams:
            if not isinstance(up, Result):
                raise TypeError(f"Expected Result in with_upstream, got {type(up).__name__}")
            upstream_claims_set.add(up.provenance.claim_id)
            for c in up.provenance.params.get("upstream_claims", ()):
                upstream_claims_set.add(str(c))
            for n in up.provenance.upstream_nodes:
                node_map[n.node_id] = n
            up_node = up.to_provenance_node()
            node_map[up_node.node_id] = up_node
            for fl in up.flags:
                if fl.code is FlagCode.UPSTREAM_TAINT_PROPAGATED:
                    continue
                k = fl.canonical_key()
                if k not in seen_flag_keys:
                    seen_flag_keys.add(k)
                    merged_flags.append(fl)
                    propagated_count += 1

        upstream_claims = tuple(sorted(upstream_claims_set))
        if (propagated_count > 0 or any(f.code is FlagCode.UPSTREAM_TAINT_PROPAGATED for f in merged_flags)):
            merged_flags = [f for f in merged_flags if f.code is not FlagCode.UPSTREAM_TAINT_PROPAGATED]
            n_non_meta = sum(1 for f in merged_flags if f.code is not FlagCode.UPSTREAM_TAINT_PROPAGATED)
            merged_flags.append(
                Flag(
                    FlagCode.UPSTREAM_TAINT_PROPAGATED,
                    {"n_propagated": n_non_meta, "upstream_claims": upstream_claims},
                )
            )

        new_params = dict(self.provenance.params)
        if upstream_claims:
            new_params["upstream_claims"] = upstream_claims
        ordered_nodes = tuple(node_map[k] for k in sorted(node_map.keys()))
        new_prov = Provenance(
            claim_id=self.provenance.claim_id,
            function=self.provenance.function,
            enter_core_version=self.provenance.enter_core_version,
            params=new_params,
            seed_lineage=self.provenance.seed_lineage,
            input_digests=dict(self.provenance.input_digests),
            rubric=self.provenance.rubric,
            upstream_nodes=ordered_nodes,
        )
        return Result(
            value=self.value,
            flags=tuple(merged_flags),
            provenance=new_prov,
            schema=self.schema,
        )


@dataclass(frozen=True, slots=True)
class ScientificResult(Generic[T]):
    """Universal scientific result envelope v2 separating computational, numerical, and statistical status."""

    value: T
    method_id: str
    method_version: str
    schema_version: str
    result_status: ResultStatus
    statistical_scope: StatisticalScope
    numerical_status: NumericalStatus
    uncertainty_status: UncertaintyStatus
    flags: tuple[Flag, ...]
    provenance: Provenance
    validation_profile: ValidationStatus = ValidationStatus.IMPLEMENTED

    def __post_init__(self) -> None:
        object.__setattr__(self, "flags", tuple(self.flags))
        if isinstance(self.value, (dict, list, set, np.ndarray)):
            object.__setattr__(self, "value", _freeze_value(self.value))

    @classmethod
    def from_result(
        cls,
        res: Result[T],
        *,
        result_status: ResultStatus = ResultStatus.COMPLETED,
        statistical_scope: StatisticalScope = StatisticalScope.NUMERICAL_DIAGNOSTIC,
        numerical_status: NumericalStatus = NumericalStatus.STABLE,
        uncertainty_status: UncertaintyStatus = UncertaintyStatus.DESCRIPTIVE,
        validation_profile: ValidationStatus = ValidationStatus.IMPLEMENTED,
    ) -> ScientificResult[T]:
        return cls(
            value=res.value,
            method_id=res.provenance.function,
            method_version=res.provenance.enter_core_version,
            schema_version=__result_schema_version__,
            result_status=result_status,
            statistical_scope=statistical_scope,
            numerical_status=numerical_status,
            uncertainty_status=uncertainty_status,
            flags=res.flags,
            provenance=res.provenance,
            validation_profile=validation_profile,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "method_version": self.method_version,
            "schema_version": self.schema_version,
            "result_status": self.result_status.value,
            "statistical_scope": self.statistical_scope.value,
            "numerical_status": self.numerical_status.value,
            "uncertainty_status": self.uncertainty_status.value,
            "validation_profile": self.validation_profile.value,
            "flags": [f.to_dict() for f in self.flags],
            "provenance": self.provenance.to_dict(),
            "value": _to_jsonable(self.value),
        }


@dataclass(frozen=True, slots=True)
class ExperimentalResult(Generic[T]):
    """Isolated result envelope for enter_core.experimental (NOT a subclass of Result)."""

    value: T
    provenance: Provenance
    warning: str
    schema: str = "enter_core/experimental@1"
    is_experimental: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.value, (dict, list, set, np.ndarray)):
            object.__setattr__(self, "value", _freeze_value(self.value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "is_experimental": True,
            "warning": self.warning,
            "value": _to_jsonable(self.value),
            "provenance": self.provenance.to_dict(),
        }

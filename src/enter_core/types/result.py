"""Result envelope, typed flags, monotonic taint chaining, documentary rubric, and experimental isolation.

Implements ADR-005, NineSheet-A documentary rubric, and I-B-G-Cert-A / Oai279-A monotonic taint chaining.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, Mapping, TypeVar

from enter_core._version import __version__

T = TypeVar("T")


class ExperimentalWarning(UserWarning):
    """Issued by functions in enter_core.experimental."""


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


@dataclass(frozen=True, slots=True)
class Flag:
    """Typed flag with optional structured numerical detail."""

    code: FlagCode
    detail: Mapping[str, Any] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.code, FlagCode):
            raise TypeError(f"Expected FlagCode, got {type(self.code).__name__}")
        if not isinstance(self.detail, dict):
            object.__setattr__(self, "detail", dict(self.detail))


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
class Provenance:
    """Machine-readable provenance attached to every Result and ExperimentalResult."""

    claim_id: str
    function: str
    enter_core_version: str = __version__
    params: Mapping[str, Any] = ()  # type: ignore[assignment]
    seed_lineage: tuple[int, ...] | None = None
    input_digests: Mapping[str, str] = ()  # type: ignore[assignment]
    rubric: DocumentaryRubric | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.params, dict):
            object.__setattr__(self, "params", dict(self.params))
        if not isinstance(self.input_digests, dict):
            object.__setattr__(self, "input_digests", dict(self.input_digests))


@dataclass(frozen=True, slots=True)
class Result(Generic[T]):
    """Validated result envelope for production enter_core functions."""

    value: T
    flags: tuple[Flag, ...]
    provenance: Provenance
    schema: str

    def has_flag(self, code: FlagCode) -> bool:
        return any(f.code is code for f in self.flags)

    def with_upstream(self, *upstreams: Result[Any]) -> Result[T]:
        """Monotonic taint chaining (I-B-G-Cert-A / Oai279-A): propagate all upstream flags
        and claim IDs onto this result without erasing existing flags or breaking envelope schema.
        """
        merged_flags: list[Flag] = list(self.flags)
        upstream_claims: list[str] = list(self.provenance.params.get("upstream_claims", []))
        propagated_codes: list[str] = []
        for up in upstreams:
            if not isinstance(up, Result):
                raise TypeError(f"Expected Result in with_upstream, got {type(up).__name__}")
            if up.provenance.claim_id not in upstream_claims:
                upstream_claims.append(up.provenance.claim_id)
            for fl in up.flags:
                merged_flags.append(fl)
                propagated_codes.append(fl.code.value)
        if propagated_codes and not any(f.code is FlagCode.UPSTREAM_TAINT_PROPAGATED for f in merged_flags):
            merged_flags.append(
                Flag(
                    FlagCode.UPSTREAM_TAINT_PROPAGATED,
                    {"n_propagated": len(propagated_codes), "upstream_claims": upstream_claims},
                )
            )
        new_params = dict(self.provenance.params)
        if upstream_claims:
            new_params["upstream_claims"] = upstream_claims
        new_prov = Provenance(
            claim_id=self.provenance.claim_id,
            function=self.provenance.function,
            enter_core_version=self.provenance.enter_core_version,
            params=new_params,
            seed_lineage=self.provenance.seed_lineage,
            input_digests=dict(self.provenance.input_digests),
            rubric=self.provenance.rubric,
        )
        return Result(
            value=self.value,
            flags=tuple(merged_flags),
            provenance=new_prov,
            schema=self.schema,
        )


@dataclass(frozen=True, slots=True)
class ExperimentalResult(Generic[T]):
    """Isolated result envelope for enter_core.experimental (NOT a subclass of Result)."""

    value: T
    provenance: Provenance
    warning: str
    schema: str = "enter_core/experimental@1"

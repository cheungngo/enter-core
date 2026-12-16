"""CORE-06: Verified backend execution certificates (ESI-016)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class BackendStatus(str, Enum):
    """Explicit backend execution lifecycle distinguishing import from verified execution (CORE-06)."""

    INSTALLED = "INSTALLED"
    IMPORTED = "IMPORTED"
    CAPABILITY_AVAILABLE = "CAPABILITY_AVAILABLE"
    DISPATCHED = "DISPATCHED"
    EXECUTED = "EXECUTED"
    VALIDATED = "VALIDATED"
    REFERENCE_EQUIVALENT = "REFERENCE_EQUIVALENT"


@dataclass(frozen=True, slots=True)
class BackendExecutionCertificate:
    """Immutable certificate recording which backend actually executed an operation (ESI-016).

    A fallback implementation never inherits the certification of the requested backend.
    """

    operation: str
    requested_backend: str
    executed_backend: str
    implementation_version: str
    implementation_commit: str
    fallback_used: bool
    input_digest: str
    output_digest: str
    validation_status: str
    backend_status: BackendStatus

    def __post_init__(self) -> None:
        if self.fallback_used and self.backend_status in {
            BackendStatus.VALIDATED,
            BackendStatus.REFERENCE_EQUIVALENT,
        }:
            raise ValueError(
                "ESI-016 violation: fallback implementation cannot inherit VALIDATED or REFERENCE_EQUIVALENT status."
            )
        if self.requested_backend != self.executed_backend and not self.fallback_used:
            raise ValueError(
                "ESI-016 violation: requested_backend != executed_backend must set fallback_used=True."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "requested_backend": self.requested_backend,
            "executed_backend": self.executed_backend,
            "implementation_version": self.implementation_version,
            "implementation_commit": self.implementation_commit,
            "fallback_used": self.fallback_used,
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "validation_status": self.validation_status,
            "backend_status": self.backend_status.value,
        }


def _sha256_payload(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def emit_backend_certificate(
    *,
    operation: str,
    requested_backend: str,
    executed_backend: str,
    implementation_version: str,
    input_payload: Any,
    output_payload: Any,
    implementation_commit: str = "unknown",
    validation_status: str = "PASSED",
    backend_status: BackendStatus | None = None,
) -> BackendExecutionCertificate:
    """Construct a verified BackendExecutionCertificate, downgrading status on fallback."""
    fallback = requested_backend != executed_backend
    status = backend_status
    if status is None:
        status = BackendStatus.EXECUTED if fallback else BackendStatus.VALIDATED
    elif fallback and status in {BackendStatus.VALIDATED, BackendStatus.REFERENCE_EQUIVALENT}:
        status = BackendStatus.EXECUTED

    return BackendExecutionCertificate(
        operation=operation,
        requested_backend=requested_backend,
        executed_backend=executed_backend,
        implementation_version=implementation_version,
        implementation_commit=implementation_commit,
        fallback_used=fallback,
        input_digest=_sha256_payload(input_payload),
        output_digest=_sha256_payload(output_payload),
        validation_status="FALLBACK_EXECUTED" if fallback else validation_status,
        backend_status=status,
    )

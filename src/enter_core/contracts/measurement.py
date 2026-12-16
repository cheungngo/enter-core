"""CORE-01 & CORE-02: Scientific quantity type system and typed missingness 2.0 (ENTER-SIS 2.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np


class DomainCompatibilityError(TypeError):
    """Raised when a scientific quantity is passed to an incompatible statistical operation."""


class QuantityKind(str, Enum):
    """Canonical scientific quantity types preventing silent domain substitution (CORE-01)."""

    RAW_COUNT = "raw_count"
    NORMALIZED_COUNT = "normalized_count"
    LOG_NORMALIZED_EXPRESSION = "log_expression"
    TPM = "tpm"
    CPM = "cpm"
    EQTL_BETA = "eqtl_beta"
    SQTL_BETA = "sqtl_beta"
    PREDICTION_WEIGHT = "prediction_weight"
    GWAS_LOG_ODDS = "gwas_log_odds"
    GWAS_Z = "gwas_z"
    TEST_STATISTIC = "test_statistic"
    POSTERIOR_PROBABILITY = "posterior_probability"
    HERITABILITY = "heritability"


class MeasurementAvailability(str, Enum):
    """Typed missingness 2.0 separating observed zeros from unavailability (CORE-02 / ESI-001)."""

    OBSERVED = "OBSERVED"
    OBSERVED_ZERO = "OBSERVED_ZERO"
    NOT_MEASURED = "NOT_MEASURED"
    NOT_PRESENT_IN_REFERENCE = "NOT_PRESENT_IN_REFERENCE"
    BELOW_DETECTION_LIMIT = "BELOW_DETECTION_LIMIT"
    UNRESOLVED_IDENTIFIER = "UNRESOLVED_IDENTIFIER"
    INSUFFICIENT_DONORS = "INSUFFICIENT_DONORS"
    INSUFFICIENT_CELLS = "INSUFFICIENT_CELLS"
    NO_VALID_INSTRUMENT = "NO_VALID_INSTRUMENT"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    PARTIAL_DOWNLOAD = "PARTIAL_DOWNLOAD"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID_MEASUREMENT = "INVALID_MEASUREMENT"


# Permitted exposure QuantityKind values per statistical operation.
_ALLOWED_EXPOSURES: Mapping[str, frozenset[QuantityKind]] = {
    "cis_mr": frozenset({QuantityKind.EQTL_BETA, QuantityKind.SQTL_BETA}),
    "marginal_eqtl_mr": frozenset({QuantityKind.EQTL_BETA}),
    "sqtl_mr": frozenset({QuantityKind.SQTL_BETA}),
    "prediction_twas": frozenset({QuantityKind.PREDICTION_WEIGHT}),
    "colocalization": frozenset(
        {QuantityKind.EQTL_BETA, QuantityKind.SQTL_BETA, QuantityKind.GWAS_LOG_ODDS, QuantityKind.GWAS_Z}
    ),
    "stratified_ldsc": frozenset({QuantityKind.GWAS_Z, QuantityKind.TEST_STATISTIC}),
    "cis_window_enrichment": frozenset({QuantityKind.GWAS_Z, QuantityKind.TEST_STATISTIC}),
    "differential_expression": frozenset(
        {
            QuantityKind.RAW_COUNT,
            QuantityKind.NORMALIZED_COUNT,
            QuantityKind.LOG_NORMALIZED_EXPRESSION,
            QuantityKind.TPM,
            QuantityKind.CPM,
        }
    ),
}


@dataclass(frozen=True, slots=True)
class ScientificQuantity:
    """Self-describing scientific quantity carrying entity, scale, build, and provenance."""

    kind: QuantityKind
    entity_id: str
    molecular_phenotype: str
    scale: str
    units: str
    source_dataset: str
    population: str = "UNSPECIFIED"
    genome_build: str | None = None
    transformation_history: tuple[str, ...] = ()
    uncertainty_provenance: str = "empirical"
    applicable_operations: tuple[str, ...] = ()

    def is_empirical_uncertainty(self) -> bool:
        return self.uncertainty_provenance not in {"synthetic", "hardcoded", "fixed_f16", "imputed"}


@dataclass(frozen=True, slots=True)
class OperationValidationResult:
    """Structured result of validate_operation()."""

    valid: bool
    status: str
    code: str
    message: str


def validate_operation(
    operation: str,
    exposure: ScientificQuantity,
    *,
    raise_on_error: bool = False,
) -> OperationValidationResult:
    """Validate that a ScientificQuantity is legally composable with `operation` (ESI-003).

    Explicitly rejects PREDICTION_WEIGHT passed to cis_mr / marginal_eqtl_mr, and rejects
    synthetic uncertainty provenance in inferential operations.
    """
    op = operation.strip().lower()
    if op in {"cis_mr", "marginal_eqtl_mr", "sqtl_mr"} and exposure.kind is QuantityKind.PREDICTION_WEIGHT:
        res = OperationValidationResult(
            valid=False,
            status="INVALID_INPUT_DOMAIN",
            code="PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT",
            message=(
                f"Operation '{operation}' requires marginal QTL estimates, not PREDICTION_WEIGHT "
                f"(entity={exposure.entity_id!r}, source={exposure.source_dataset!r})."
            ),
        )
        if raise_on_error:
            raise DomainCompatibilityError(f"{res.status}: {res.code} — {res.message}")
        return res

    if not exposure.is_empirical_uncertainty() and op in {
        "cis_mr",
        "marginal_eqtl_mr",
        "sqtl_mr",
        "colocalization",
        "stratified_ldsc",
    }:
        res = OperationValidationResult(
            valid=False,
            status="INVALID_UNCERTAINTY_PROVENANCE",
            code="SYNTHETIC_UNCERTAINTY_FORBIDDEN",
            message=(
                f"Operation '{operation}' forbids uncertainty_provenance={exposure.uncertainty_provenance!r} "
                f"(entity={exposure.entity_id!r})."
            ),
        )
        if raise_on_error:
            raise DomainCompatibilityError(f"{res.status}: {res.code} — {res.message}")
        return res

    allowed = _ALLOWED_EXPOSURES.get(op)
    if allowed is not None and exposure.kind not in allowed:
        res = OperationValidationResult(
            valid=False,
            status="INVALID_INPUT_DOMAIN",
            code=f"{exposure.kind.name}_NOT_ALLOWED_FOR_{op.upper()}",
            message=(
                f"QuantityKind.{exposure.kind.name} is not permitted for operation '{operation}'; "
                f"allowed={[k.value for k in sorted(allowed, key=lambda x: x.value)]}."
            ),
        )
        if raise_on_error:
            raise DomainCompatibilityError(f"{res.status}: {res.code} — {res.message}")
        return res

    return OperationValidationResult(
        valid=True,
        status="VALID",
        code="OK",
        message=f"QuantityKind.{exposure.kind.name} is valid for '{operation}'.",
    )


@dataclass(frozen=True)
class MeasurementMatrix:
    """Typed measurement matrix preserving observed zeros separately from unavailable entries (CORE-02).

    Prevents silent `fillna(0.0)` or missing-column zero-filling across heterogeneous platforms.
    """

    values: np.ndarray
    observed_mask: np.ndarray
    availability: tuple[tuple[MeasurementAvailability, ...], ...]
    row_ids: tuple[str, ...]
    col_ids: tuple[str, ...]
    source_identity: str
    detection_status: tuple[tuple[bool, ...], ...] = field(default=())
    missing_reasons: Mapping[tuple[int, int], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=float)
        mask = np.asarray(self.observed_mask, dtype=bool)
        if arr.ndim != 2:
            raise ValueError(f"MeasurementMatrix.values must be 2D; got shape {arr.shape}")
        if mask.shape != arr.shape:
            raise ValueError(f"observed_mask shape {mask.shape} != values shape {arr.shape}")
        if len(self.row_ids) != arr.shape[0] or len(self.col_ids) != arr.shape[1]:
            raise ValueError("row_ids/col_ids length must match matrix dimensions.")
        if len(self.availability) != arr.shape[0] or any(len(r) != arr.shape[1] for r in self.availability):
            raise ValueError("availability grid shape must match matrix dimensions.")

    @classmethod
    def from_records(
        cls,
        row_ids: Sequence[str],
        col_ids: Sequence[str],
        records: Mapping[str, Mapping[str, float | None]],
        *,
        measured_cols: set[str] | None = None,
        source_identity: str = "unspecified",
    ) -> "MeasurementMatrix":
        """Build a MeasurementMatrix distinguishing OBSERVED_ZERO from NOT_MEASURED."""
        n_rows, n_cols = len(row_ids), len(col_ids)
        vals = np.full((n_rows, n_cols), np.nan, dtype=float)
        mask = np.zeros((n_rows, n_cols), dtype=bool)
        avail_rows: list[tuple[MeasurementAvailability, ...]] = []
        det_rows: list[tuple[bool, ...]] = []
        reasons: dict[tuple[int, int], str] = {}

        for i, rid in enumerate(row_ids):
            rec = records.get(rid, {})
            a_row: list[MeasurementAvailability] = []
            d_row: list[bool] = []
            for j, cid in enumerate(col_ids):
                if measured_cols is not None and cid not in measured_cols:
                    a_row.append(MeasurementAvailability.NOT_MEASURED)
                    d_row.append(False)
                    reasons[(i, j)] = f"Feature {cid!r} not measured on platform {source_identity!r}"
                elif cid not in rec or rec[cid] is None:
                    a_row.append(MeasurementAvailability.NOT_MEASURED)
                    d_row.append(False)
                    reasons[(i, j)] = f"Feature {cid!r} absent for observation {rid!r}"
                else:
                    v = float(rec[cid])
                    if not math.isfinite(v):
                        a_row.append(MeasurementAvailability.INVALID_MEASUREMENT)
                        d_row.append(False)
                        reasons[(i, j)] = f"Non-finite measurement {v!r}"
                    else:
                        vals[i, j] = v
                        mask[i, j] = True
                        if v == 0.0:
                            a_row.append(MeasurementAvailability.OBSERVED_ZERO)
                            d_row.append(False)
                        else:
                            a_row.append(MeasurementAvailability.OBSERVED)
                            d_row.append(v > 0.0)
            avail_rows.append(tuple(a_row))
            det_rows.append(tuple(d_row))

        return cls(
            values=vals,
            observed_mask=mask,
            availability=tuple(avail_rows),
            row_ids=tuple(row_ids),
            col_ids=tuple(col_ids),
            source_identity=source_identity,
            detection_status=tuple(det_rows),
            missing_reasons=reasons,
        )

    def column_observed_values(self, col_id: str) -> np.ndarray:
        """Return ONLY observed values for `col_id`, never coercing NOT_MEASURED to 0.0."""
        if col_id not in self.col_ids:
            raise KeyError(f"Feature {col_id!r} not in MeasurementMatrix (status=NOT_MEASURED; never coerced to 0.0).")
        j = self.col_ids.index(col_id)
        m = self.observed_mask[:, j]
        return self.values[m, j].copy()

    def availability_summary(self, col_id: str) -> dict[str, int]:
        if col_id not in self.col_ids:
            return {MeasurementAvailability.NOT_MEASURED.value: len(self.row_ids)}
        j = self.col_ids.index(col_id)
        counts: dict[str, int] = {}
        for i in range(len(self.row_ids)):
            st = self.availability[i][j].value
            counts[st] = counts[st] + 1 if st in counts else 1
        return counts

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "source_identity": self.source_identity,
            "n_rows": len(self.row_ids),
            "n_cols": len(self.col_ids),
            "observed_fraction": float(np.mean(self.observed_mask)) if self.observed_mask.size else 0.0,
            "n_not_measured": sum(
                1
                for row in self.availability
                for cell in row
                if cell in {MeasurementAvailability.NOT_MEASURED, MeasurementAvailability.NOT_PRESENT_IN_REFERENCE}
            ),
            "n_observed_zero": sum(
                1 for row in self.availability for cell in row if cell is MeasurementAvailability.OBSERVED_ZERO
            ),
        }

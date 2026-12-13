"""Reason-preserving lifted missing-value algebra (ADR-001; Oai290/A)."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Generic, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


class MissingReason(str, Enum):
    """Canonical union of missingness reasons across cgr_enter and Enter-TWAS."""

    MISSING_INSTRUMENT = "MISSING_INSTRUMENT"
    NOT_PROFILED = "NOT_PROFILED"
    UNINSTRUMENTED = "UNINSTRUMENTED"
    PENDING_EXTERNAL = "PENDING_EXTERNAL"
    LD_UNRESOLVED = "LD_UNRESOLVED"
    LD_MISMATCH_QUARANTINED = "LD_MISMATCH_QUARANTINED"
    CONE_DISCORDANT = "CONE_DISCORDANT"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    QC_FAIL = "QC_FAIL"
    INVALID_INPUT = "INVALID_INPUT"
    LOW_COVERAGE = "LOW_COVERAGE"
    NOT_COMPUTED = "NOT_COMPUTED"
    NOT_EVALUATED = "NOT_EVALUATED"
    NO_OVERLAP_SNPS = "NO_OVERLAP_SNPS"
    UNMEASURED_LAYER = "UNMEASURED_LAYER"
    PALINDROMIC_DROPPED = "PALINDROMIC_DROPPED"
    WEIGHT_FIT_FAILED = "WEIGHT_FIT_FAILED"
    DELETION_TRACE_FAILURE = "DELETION_TRACE_FAILURE"
    PSEUDOREPLICATION = "PSEUDOREPLICATION"
    DIVISION_BY_ZERO = "DIVISION_BY_ZERO"
    NON_FINITE = "NON_FINITE"
    UNDERPOWERED = "UNDERPOWERED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    EXPERIMENTAL_INPUT = "EXPERIMENTAL_INPUT"


class MissingValueError(ValueError):
    """Raised when unwrapping or branching on a missing Lifted value."""

    def __init__(self, reasons: frozenset[MissingReason]) -> None:
        self.reasons = reasons
        labels = ", ".join(sorted(r.value for r in reasons))
        super().__init__(f"Cannot unwrap missing Lifted value; reasons=[{labels}]")


@dataclass(frozen=True, slots=True)
class Lifted(Generic[T]):
    """Reason-preserving lifted value.

    Arithmetic propagates missingness with the union of reasons.
    Truthiness, ordering, equality, and float() raise TypeError so missing values
    can never silently coerce to False, 0.0, or NaN at decision points.
    """

    _value: T | None
    reasons: frozenset[MissingReason] = frozenset()

    def __post_init__(self) -> None:
        if self._value is None and not self.reasons:
            raise ValueError("A missing Lifted value must state at least one MissingReason.")
        if self._value is not None and self.reasons:
            raise ValueError("An observed Lifted value cannot carry missing reasons.")

    @classmethod
    def of(cls, v: Any) -> Lifted[float]:
        """Construct a Lifted[float] from a real number; non-finite values become NON_FINITE."""
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            raise TypeError(f"Lifted.of requires a real number, got {type(v).__name__}")
        fv = float(v)
        if not math.isfinite(fv):
            return cls(None, frozenset({MissingReason.NON_FINITE}))
        return cls(fv)

    @classmethod
    def of_bool(cls, v: Any) -> Lifted[bool]:
        """Construct a Lifted[bool] from an explicit bool (rejects ints/floats)."""
        if not isinstance(v, (bool, np.bool_)):
            raise TypeError(f"Lifted.of_bool requires a bool, got {type(v).__name__}")
        return cls(bool(v))

    @classmethod
    def missing(cls, *reasons: MissingReason) -> Lifted[Any]:
        """Construct a missing Lifted value with one or more explicit reasons."""
        if not reasons:
            raise ValueError("A missing value must state at least one MissingReason.")
        for r in reasons:
            if not isinstance(r, MissingReason):
                raise TypeError(f"Expected MissingReason, got {type(r).__name__}")
        return cls(None, frozenset(reasons))

    @property
    def is_missing(self) -> bool:
        return self._value is None

    def unwrap(self) -> T:
        """Return the underlying value or raise MissingValueError."""
        if self._value is None:
            raise MissingValueError(self.reasons)
        return self._value

    def same_as(self, other: object, *, tol: float = 0.0) -> bool:
        """Explicit structural comparison (safe replacement for ==)."""
        if not isinstance(other, Lifted):
            return False
        if self.is_missing and other.is_missing:
            return self.reasons == other.reasons
        if self.is_missing or other.is_missing:
            return False
        if isinstance(self._value, float) and isinstance(other._value, float) and tol > 0.0:
            return math.isclose(self._value, other._value, rel_tol=tol, abs_tol=tol)
        return self._value == other._value

    def __bool__(self) -> bool:
        raise TypeError("Lifted values have no truth value; use .is_missing or .unwrap().")

    def __float__(self) -> float:
        raise TypeError("Do not coerce Lifted via float(); use .unwrap() after checking .is_missing.")

    def __int__(self) -> int:
        raise TypeError("Do not coerce Lifted via int(); use .unwrap() after checking .is_missing.")

    def __eq__(self, other: object) -> bool:
        raise TypeError("Use .same_as() or .unwrap() instead of == on Lifted values.")

    def __ne__(self, other: object) -> bool:
        raise TypeError("Use not .same_as() or .unwrap() instead of != on Lifted values.")

    def __lt__(self, other: object) -> bool:
        raise TypeError("Order via .unwrap() after an explicit missingness check.")

    def __le__(self, other: object) -> bool:
        raise TypeError("Order via .unwrap() after an explicit missingness check.")

    def __gt__(self, other: object) -> bool:
        raise TypeError("Order via .unwrap() after an explicit missingness check.")

    def __ge__(self, other: object) -> bool:
        raise TypeError("Order via .unwrap() after an explicit missingness check.")

    __hash__ = None  # type: ignore[assignment]

    def _lift2(
        self, other: Any, fn: Callable[[float, float], float], *, reverse: bool = False
    ) -> Lifted[float]:
        if isinstance(other, bool) or not isinstance(
            other, (Lifted, int, float, np.floating, np.integer)
        ):
            raise TypeError(f"Unsupported operand type for Lifted arithmetic: {type(other).__name__}")
        other_l = other if isinstance(other, Lifted) else Lifted.of(other)
        left, right = (other_l, self) if reverse else (self, other_l)
        if left.is_missing or right.is_missing:
            return Lifted(None, left.reasons | right.reasons)
        lv, rv = left._value, right._value
        if isinstance(lv, bool) or isinstance(rv, bool) or not isinstance(lv, (int, float)) or not isinstance(rv, (int, float)):
            raise TypeError("Arithmetic is only defined on numeric Lifted values.")
        return Lifted.of(fn(float(lv), float(rv)))

    def __add__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.add)

    def __radd__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.add, reverse=True)

    def __sub__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.sub)

    def __rsub__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.sub, reverse=True)

    def __mul__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.mul)

    def __rmul__(self, other: Any) -> Lifted[float]:
        return self._lift2(other, operator.mul, reverse=True)

    def _div(self, other: Any, *, reverse: bool = False) -> Lifted[float]:
        if isinstance(other, bool) or not isinstance(
            other, (Lifted, int, float, np.floating, np.integer)
        ):
            raise TypeError(f"Unsupported operand type for Lifted division: {type(other).__name__}")
        other_l = other if isinstance(other, Lifted) else Lifted.of(other)
        num, den = (other_l, self) if reverse else (self, other_l)
        if num.is_missing or den.is_missing:
            return Lifted(None, num.reasons | den.reasons)
        dv = float(den._value)  # type: ignore[arg-type]
        if dv == 0.0:
            return Lifted.missing(MissingReason.DIVISION_BY_ZERO)
        return Lifted.of(float(num._value) / dv)  # type: ignore[arg-type]

    def __truediv__(self, other: Any) -> Lifted[float]:
        return self._div(other, reverse=False)

    def __rtruediv__(self, other: Any) -> Lifted[float]:
        return self._div(other, reverse=True)

    def __neg__(self) -> Lifted[float]:
        if self.is_missing:
            return Lifted(None, self.reasons)
        if isinstance(self._value, bool) or not isinstance(self._value, (int, float)):
            raise TypeError("Unary negation requires a numeric Lifted value.")
        return Lifted.of(-float(self._value))

    def __abs__(self) -> Lifted[float]:
        if self.is_missing:
            return Lifted(None, self.reasons)
        if isinstance(self._value, bool) or not isinstance(self._value, (int, float)):
            raise TypeError("abs() requires a numeric Lifted value.")
        return Lifted.of(abs(float(self._value)))

    def to_dict(self) -> dict[str, Any]:
        if self.is_missing:
            return {
                "status": "MISSING",
                "value": None,
                "reasons": sorted(r.value for r in self.reasons),
            }
        return {"status": "OBSERVED", "value": self._value, "reasons": []}


@dataclass(frozen=True, slots=True)
class LiftedMeanResult:
    """Result of computing a coverage-checked mean over Lifted values."""

    mean: Lifted[float]
    n_total: int
    n_observed: int
    coverage: float
    missing_reasons: frozenset[MissingReason]


def lifted_mean(
    values: Sequence[Lifted[float] | float | int],
    *,
    min_coverage: float = 0.0,
) -> LiftedMeanResult:
    """Compute mean over Lifted values without zero-imputation."""
    if not (0.0 <= min_coverage <= 1.0):
        raise ValueError("min_coverage must be in [0, 1].")
    n_total = len(values)
    if n_total == 0:
        return LiftedMeanResult(
            mean=Lifted.missing(MissingReason.INVALID_INPUT),
            n_total=0,
            n_observed=0,
            coverage=0.0,
            missing_reasons=frozenset({MissingReason.INVALID_INPUT}),
        )
    observed: list[float] = []
    reasons: set[MissingReason] = set()
    for item in values:
        lv = item if isinstance(item, Lifted) else Lifted.of(item)
        if lv.is_missing:
            reasons.update(lv.reasons)
        else:
            observed.append(float(lv.unwrap()))
    n_obs = len(observed)
    cov = n_obs / n_total
    if n_obs == 0 or cov < min_coverage:
        all_r = frozenset(reasons | {MissingReason.LOW_COVERAGE})
        return LiftedMeanResult(
            mean=Lifted(None, all_r),
            n_total=n_total,
            n_observed=n_obs,
            coverage=cov,
            missing_reasons=all_r,
        )
    return LiftedMeanResult(
        mean=Lifted.of(float(np.mean(observed))),
        n_total=n_total,
        n_observed=n_obs,
        coverage=cov,
        missing_reasons=frozenset(reasons),
    )


_MISSING_STRING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "nan", "n/a", "none", "null", "inf", "-inf", "+inf", "⊥", "missing", "missing_sentinel"}
)


def is_missing_token(value: Any) -> bool:
    """Return True if *value* represents a lifted missing value, non-finite float, or serialized sentinel."""
    if value is None:
        return True
    if isinstance(value, Lifted):
        return value.is_missing
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value))
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in _MISSING_STRING_TOKENS:
            return True
        if s.startswith("MissingSentinel(") or s.startswith("Lifted.missing(") or s.startswith("⊥("):
            return True
        return False
    # duck-type MissingSentinel / LiftedValue from standalone repos
    cls_name = type(value).__name__
    if cls_name in {"MissingSentinel", "LiftedValue"}:
        if hasattr(value, "is_missing"):
            return bool(value.is_missing)
        return True
    return False


def _infer_reason_from_token(token: str) -> MissingReason:
    upper = token.upper()
    for reason in MissingReason:
        if reason.name in upper or reason.value.upper() in upper:
            return reason
    return MissingReason.NOT_EVALUATED


def parse_lifted_scalar(
    value: Any,
    *,
    default_reason: MissingReason = MissingReason.NOT_EVALUATED,
) -> Lifted[float]:
    """Parse a scalar from CSV/Parquet/JSON into ``Lifted[float]`` without silent zero coercion.

    Handles numeric scalars, ``Lifted``, stringified ``MissingSentinel('...')``,
    ``Lifted.missing(...)``, ``⊥(...)``, and standard NA/NaN strings losslessly.
    """
    if isinstance(value, Lifted):
        if value.is_missing:
            return Lifted.missing(value.reasons)
        inner = value.unwrap()
        if isinstance(inner, bool) or not isinstance(inner, (int, float)):
            return Lifted.missing(default_reason)
        fval = float(inner)
        return Lifted.of(fval) if math.isfinite(fval) else Lifted.missing(MissingReason.NON_FINITE)
    if is_missing_token(value):
        if isinstance(value, str):
            return Lifted.missing(_infer_reason_from_token(value))
        return Lifted.missing(default_reason)
    if isinstance(value, bool):
        return Lifted.missing(default_reason)
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return Lifted.missing(default_reason)
    if not math.isfinite(fval):
        return Lifted.missing(MissingReason.NON_FINITE)
    return Lifted.of(fval)


def serialize_lifted_value(value: Lifted[Any] | float | None) -> str:
    """Serialize a ``Lifted`` scalar into a canonical CSV-safe string preserving missing reasons."""
    if value is None:
        return f"MissingSentinel({MissingReason.NOT_EVALUATED.name!r})"
    if isinstance(value, Lifted):
        if value.is_missing:
            reasons_txt = ",".join(r.name for r in value.reasons)
            return f"MissingSentinel({reasons_txt!r})"
        return str(value.unwrap())
    if isinstance(value, float) and not math.isfinite(value):
        return f"MissingSentinel({MissingReason.NON_FINITE.name!r})"
    return str(value)

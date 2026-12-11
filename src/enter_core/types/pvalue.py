"""Log-space PValue representation preventing tail underflow (ADR-002)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Tail(str, Enum):
    """Directionality / tail specification for a p-value."""

    TWO_SIDED = "TWO_SIDED"
    UPPER = "UPPER"
    LOWER = "LOWER"
    OMNIBUS = "OMNIBUS"


def _log_erfc_pos(x: float) -> float:
    """Compute log(erfc(x)) accurately for x >= 0 without underflow."""
    if x < 26.0:
        val = math.erfc(x)
        if val > 0.0:
            return math.log(val)
    # Asymptotic expansion of erfc(x) = exp(-x^2) / (sqrt(pi) * x) * (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6))
    inv_2x2 = 1.0 / (2.0 * x * x)
    series = 1.0 - inv_2x2 * (1.0 - 3.0 * inv_2x2 * (1.0 - 5.0 * inv_2x2))
    return -x * x - math.log(x) - 0.5 * math.log(math.pi) + math.log(series)


def _log_norm_sf(z: float) -> float:
    """Compute log(1 - Phi(z)) accurately for all finite z using stdlib math only."""
    if not math.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    if z >= 0.0:
        return min(0.0, _log_erfc_pos(z / math.sqrt(2.0)) - math.log(2.0))
    # z < 0: 1 - Phi(z) = Phi(|z|) = 1 - sf(|z|)
    log_tail = _log_erfc_pos(abs(z) / math.sqrt(2.0)) - math.log(2.0)
    if log_tail < -50.0:
        return -math.exp(log_tail)
    return math.log1p(-math.exp(log_tail))


@dataclass(frozen=True, slots=True)
class PValue:
    """P-value stored internally as natural log p (logp <= 0)."""

    logp: float
    tail: Tail = Tail.TWO_SIDED

    def __post_init__(self) -> None:
        if isinstance(self.logp, bool) or not isinstance(self.logp, (int, float)):
            raise TypeError(f"logp must be a real float, got {type(self.logp).__name__}")
        lp = float(self.logp)
        if math.isnan(lp) or math.isinf(lp) or lp > 0.0:
            raise ValueError(f"logp must be finite and <= 0.0, got {self.logp!r}")
        object.__setattr__(self, "logp", lp)

    @classmethod
    def from_z(cls, z: float, *, two_sided: bool = True, tail: Tail | None = None) -> PValue:
        """Construct PValue directly in log-space from a normal z-statistic."""
        if not math.isfinite(z):
            raise ValueError(f"z must be finite, got {z!r}")
        if two_sided:
            lp = _log_norm_sf(abs(z)) + math.log(2.0)
            t = tail if tail is not None else Tail.TWO_SIDED
        else:
            t = tail if tail is not None else Tail.UPPER
            lp = _log_norm_sf(z if t is Tail.UPPER else -z)
        return cls(min(lp, 0.0), tail=t)

    @classmethod
    def from_p(cls, p: float, *, tail: Tail = Tail.TWO_SIDED) -> PValue:
        """Construct PValue from p in (0, 1]; exact 0 is rejected (pass logp directly)."""
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
            raise ValueError(f"p must be a finite float in (0, 1], got {p!r}")
        if not (0.0 < p <= 1.0):
            raise ValueError(
                "p must lie in (0, 1]; a p of exactly 0 is not representable — pass logp"
            )
        return cls(math.log(float(p)), tail=tail)

    @classmethod
    def from_log10p(cls, log10p: float, *, tail: Tail = Tail.TWO_SIDED) -> PValue:
        """Construct PValue from base-10 log p <= 0."""
        if not math.isfinite(log10p) or log10p > 0.0:
            raise ValueError(f"log10p must be finite and <= 0.0, got {log10p!r}")
        return cls(float(log10p) * math.log(10.0), tail=tail)

    @property
    def p(self) -> float:
        """Linear-scale p-value (may underflow to 0.0 for display only)."""
        return math.exp(self.logp)

    @property
    def log10p(self) -> float:
        """Base-10 logarithm of the p-value."""
        return self.logp / math.log(10.0)

    def __lt__(self, other: PValue) -> bool:
        if not isinstance(other, PValue):
            return NotImplemented
        return self.logp < other.logp

    def __le__(self, other: PValue) -> bool:
        if not isinstance(other, PValue):
            return NotImplemented
        return self.logp <= other.logp

    def __gt__(self, other: PValue) -> bool:
        if not isinstance(other, PValue):
            return NotImplemented
        return self.logp > other.logp

    def __ge__(self, other: PValue) -> bool:
        if not isinstance(other, PValue):
            return NotImplemented
        return self.logp >= other.logp

    def format_compact(self) -> str:
        """Display linear p if >= 1e-4, otherwise log10p to avoid underflow to 0."""
        if self.logp >= math.log(1e-4):
            return f"p={self.p:.4g}"
        return f"log10p={self.log10p:.2f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "logp": self.logp,
            "log10p": self.log10p,
            "tail": self.tail.value,
        }

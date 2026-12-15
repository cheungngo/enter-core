"""Typed statistical quantities preventing silent scale/domain substitution (enter-core v1.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _require_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite; got {val!r}")
    return f


@dataclass(frozen=True, slots=True)
class EffectEstimate:
    """Unstandardized or explicitly declared regression effect estimate (beta)."""

    value: float
    unit: str = "raw"

    def __post_init__(self) -> None:
        _require_finite(self.value, "EffectEstimate.value")

    @classmethod
    def from_z_standardized(cls, z: "ZScore", *, declared_standardized: bool = False) -> "EffectEstimate":
        """Convert ZScore to EffectEstimate ONLY under an explicitly declared standardized model."""
        if not declared_standardized:
            raise TypeError(
                "Refusing silent substitution of ZScore for EffectEstimate; "
                "pass declared_standardized=True only for an explicitly standardized model."
            )
        return cls(value=z.value, unit="standardized_z")


@dataclass(frozen=True, slots=True)
class StandardError:
    """Strictly positive standard error."""

    value: float

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "StandardError.value")
        if v <= 0.0:
            raise ValueError(f"StandardError must be > 0; got {v}")


@dataclass(frozen=True, slots=True)
class ZScore:
    """Standardized Wald / test Z-statistic."""

    value: float

    def __post_init__(self) -> None:
        _require_finite(self.value, "ZScore.value")


from enter_core.types.pvalue import PValue  # canonical log-space PValue


@dataclass(frozen=True, slots=True)
class LogPValue:
    """Natural-log p-value <= 0."""

    value: float

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "LogPValue.value")
        if v > 0.0:
            raise ValueError(f"LogPValue must be <= 0; got {v}")


@dataclass(frozen=True, slots=True)
class PosteriorProbability:
    """Bayesian posterior probability in [0, 1] (distinct from frequentist PValue)."""

    value: float
    hypothesis: str = ""

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "PosteriorProbability.value")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"PosteriorProbability must be in [0, 1]; got {v}")


@dataclass(frozen=True, slots=True)
class PosteriorInclusionProbability:
    """Fine-mapping PIP in [0, 1] (distinct from colocalization PosteriorProbability)."""

    value: float

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "PosteriorInclusionProbability.value")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"PosteriorInclusionProbability must be in [0, 1]; got {v}")


@dataclass(frozen=True, slots=True)
class EffectAlleleFrequency:
    """Effect-allele frequency in [0, 1] (distinct from MinorAlleleFrequency)."""

    value: float

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "EffectAlleleFrequency.value")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"EffectAlleleFrequency must be in [0, 1]; got {v}")


@dataclass(frozen=True, slots=True)
class MinorAlleleFrequency:
    """Minor-allele frequency in [0, 0.5] (never silently interchangeable with EAF)."""

    value: float

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "MinorAlleleFrequency.value")
        if not (0.0 <= v <= 0.5):
            raise ValueError(f"MinorAlleleFrequency must be in [0, 0.5]; got {v}")


@dataclass(frozen=True, slots=True)
class VariantPairLD:
    """Pairwise LD measurement explicitly tagging signed r vs unsigned r^2."""

    variant_a: str
    variant_b: str
    value: float
    signed: bool = True

    def __post_init__(self) -> None:
        v = _require_finite(self.value, "VariantPairLD.value")
        if self.signed:
            if not (-1.0 - 1e-9 <= v <= 1.0 + 1e-9):
                raise ValueError(f"Signed r must be in [-1, 1]; got {v}")
        else:
            if not (0.0 <= v <= 1.0 + 1e-9):
                raise ValueError(f"Unsigned r^2 must be in [0, 1]; got {v}")


@dataclass(frozen=True)
class LDMatrix:
    """Base typed LD matrix container."""

    values: np.ndarray
    variant_ids: tuple[str, ...]
    signed: bool

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"LDMatrix must be square 2D; got {arr.shape}")
        if arr.shape[0] != len(self.variant_ids):
            raise ValueError("LDMatrix dimension does not match len(variant_ids).")
        if not np.all(np.isfinite(arr)):
            raise ValueError("LDMatrix contains non-finite values; represent missing pairs explicitly.")
        object.__setattr__(self, "values", arr)


@dataclass(frozen=True)
class SignedLDMatrix(LDMatrix):
    """Signed correlation matrix R in [-1, 1] admissible for SuSiE-RSS and Kriging LD."""

    signed: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "signed", True)
        super().__post_init__()
        if np.max(np.abs(self.values)) > 1.0 + 1e-6:
            raise ValueError("SignedLDMatrix entries must lie in [-1, 1].")
        if not np.allclose(self.values, self.values.T, atol=1e-6):
            raise ValueError("SignedLDMatrix must be symmetric.")


@dataclass(frozen=True)
class SquaredLDMatrix(LDMatrix):
    """Unsigned r^2 matrix in [0, 1]; explicitly inadmissible for signed SuSiE-RSS."""

    signed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "signed", False)
        super().__post_init__()
        if np.min(self.values) < -1e-9 or np.max(self.values) > 1.0 + 1e-6:
            raise ValueError("SquaredLDMatrix entries must lie in [0, 1].")

    def to_signed(self) -> SignedLDMatrix:
        raise TypeError(
            "Cannot convert unsigned SquaredLDMatrix (r^2) to SignedLDMatrix via sqrt(r^2): "
            "sign information is irreversibly lost."
        )


@dataclass(frozen=True)
class GenotypeCovariance:
    """Genotype covariance matrix Sigma (distinct from standardized correlation LDMatrix)."""

    values: np.ndarray
    variant_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"GenotypeCovariance must be square 2D; got {arr.shape}")
        if arr.shape[0] != len(self.variant_ids):
            raise ValueError("GenotypeCovariance dimension does not match len(variant_ids).")
        if not np.all(np.isfinite(arr)):
            raise ValueError("GenotypeCovariance contains non-finite values.")
        if np.any(np.diag(arr) < 0.0):
            raise ValueError("GenotypeCovariance diagonal variances must be >= 0.")
        object.__setattr__(self, "values", arr)

    @property
    def genotype_sds(self) -> np.ndarray:
        return np.sqrt(np.diag(self.values))

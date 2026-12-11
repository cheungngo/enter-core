"""Allele relation classifier, strand-flip/swap harmoniser, and DomainCone (fixes H1-H3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum, auto

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


class AlleleRelation(Enum):
    IDENTICAL = auto()
    SWAPPED = auto()
    STRAND_FLIP = auto()
    STRAND_FLIP_SWAPPED = auto()
    PALINDROMIC = auto()


class EAFKind(str, Enum):
    EAF = "EAF"
    MAF = "MAF"
    UNKNOWN = "UNKNOWN"


class Compartment(str, Enum):
    CNS_CORTEX = "UBERON:0000956"
    CNS_FRONTAL_CORTEX = "UBERON:0001870"
    CNS_SUBCORTEX = "UBERON:0002616"
    CNS_ASTROCYTE = "CL:0000127"
    PERIPHERAL_BLOOD = "UBERON:0000178"
    ARTERIAL_WALL = "UBERON:0001637"


class Stage(str, Enum):
    FETAL = "HsapDv:0000037"
    ADULT = "HsapDv:0000087"
    AGED = "HsapDv:0000093"


class Polarity(str, Enum):
    DISEASE_LIABILITY = "DISEASE_LIABILITY"
    SYMPTOM_SLEEP = "SYMPTOM_SLEEP"
    SYMPTOM_MOOD = "SYMPTOM_MOOD"
    DRUG_REVERSAL = "DRUG_REVERSAL"


class MolecularLayer(str, Enum):
    CAQTL = "CAQTL"
    MQTL = "MQTL"
    SQTL_APA = "SQTL_APA"
    EQTL = "EQTL"
    PQTL = "PQTL"
    TWAS = "TWAS"


@dataclass(frozen=True, slots=True)
class DomainCone:
    compartment: Compartment
    stage: Stage
    polarity: Polarity
    layer: MolecularLayer


@dataclass(frozen=True, slots=True)
class TypedEffect:
    """Strictly typed genetic effect record requiring full harmonisation metadata."""

    variant_id: str
    gene: str
    trait: str
    ancestry: str
    genome_build: str
    effect_scale: str
    effect_allele: str
    other_allele: str
    beta: float
    se: float
    cone: DomainCone
    eaf: float | None = None
    eaf_kind: EAFKind = EAFKind.UNKNOWN
    n_samples: int | None = None
    study_id: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.beta):
            raise ValueError("beta must be finite.")
        if not math.isfinite(self.se) or self.se <= 0.0:
            raise ValueError("se must be finite and strictly positive.")
        if self.eaf is not None and not (0.0 < self.eaf < 1.0):
            raise ValueError(f"eaf must lie in (0, 1), got {self.eaf}")
        if self.eaf_kind is EAFKind.MAF and self.eaf is not None and self.eaf > 0.5:
            raise ValueError("MAF cannot exceed 0.5.")


class IncompatibleAllelesError(ValueError):
    """Raised when observed alleles cannot be mapped to reference alleles."""


class AmbiguousPalindromeError(ValueError):
    """Raised when a palindromic variant cannot be unambiguously resolved."""


def _complement(allele: str) -> str:
    a = allele.strip().upper()
    if not a or any(ch not in _COMPLEMENT for ch in a):
        raise IncompatibleAllelesError(f"Non-ACGT allele {allele!r} cannot be complemented.")
    return "".join(_COMPLEMENT[ch] for ch in a)


def classify_alleles(ea: str, oa: str, ref_ea: str, ref_oa: str) -> AlleleRelation:
    """Classify allele alignment relation; raises IncompatibleAllelesError first (fix H1)."""
    ea_u, oa_u = ea.strip().upper(), oa.strip().upper()
    rea_u, roa_u = ref_ea.strip().upper(), ref_oa.strip().upper()
    if ea_u == oa_u or rea_u == roa_u:
        raise IncompatibleAllelesError(f"Degenerate allele pair: ({ea_u}, {oa_u}) vs ({rea_u}, {roa_u})")

    comp_ea, comp_oa = _complement(ea_u), _complement(oa_u)
    is_pal = (comp_ea == oa_u) and (comp_oa == ea_u)

    # Fix H1: incompatible alleles MUST raise before palindrome logic
    valid_sets = ({ea_u, oa_u} == {rea_u, roa_u}) or ({comp_ea, comp_oa} == {rea_u, roa_u})
    if not valid_sets:
        raise IncompatibleAllelesError(
            f"Incompatible alleles ({ea_u}/{oa_u}) vs reference ({rea_u}/{roa_u})."
        )

    if is_pal:
        return AlleleRelation.PALINDROMIC
    if ea_u == rea_u and oa_u == roa_u:
        return AlleleRelation.IDENTICAL
    if ea_u == roa_u and oa_u == rea_u:
        return AlleleRelation.SWAPPED
    if comp_ea == rea_u and comp_oa == roa_u:
        return AlleleRelation.STRAND_FLIP
    if comp_ea == roa_u and comp_oa == rea_u:
        return AlleleRelation.STRAND_FLIP_SWAPPED
    raise IncompatibleAllelesError(f"Unresolvable alleles ({ea_u}/{oa_u}) vs ({rea_u}/{roa_u}).")


@dataclass(frozen=True, slots=True)
class HarmoniseOut:
    effect: TypedEffect | None
    relation: AlleleRelation
    flipped: bool
    dropped: bool
    drop_reason: str | None = None


@claim("META.HARMONISE")
def harmonise_alleles(
    effect: TypedEffect,
    ref_ea: str,
    ref_oa: str,
    *,
    ref_eaf: float | None = None,
    ref_eaf_kind: EAFKind = EAFKind.UNKNOWN,
    palindromic_maf_threshold: float = 0.42,
    on_ambiguous: str = "raise",
) -> Result[HarmoniseOut]:
    """Harmonise a TypedEffect to reference alleles (fixes H1, H2, H3).

    - Fix H1: Incompatible alleles always raise IncompatibleAllelesError.
    - Fix H2: Every swap flips both beta and EAF (1 - eaf).
    - Fix H3: MAF is never accepted as EAF; palindromic SNPs require true EAF on both sides
      with MAF <= palindromic_maf_threshold.
    """
    if on_ambiguous not in ("raise", "drop"):
        raise ValueError("on_ambiguous must be 'raise' or 'drop'.")
    rel = classify_alleles(effect.effect_allele, effect.other_allele, ref_ea, ref_oa)
    rea_u, roa_u = ref_ea.strip().upper(), ref_oa.strip().upper()
    entry = harmonise_alleles.__enter_claim__  # type: ignore[attr-defined]

    def _drop_or_raise(msg: str) -> Result[HarmoniseOut]:
        if on_ambiguous == "raise":
            raise AmbiguousPalindromeError(msg)
        return Result(
            value=HarmoniseOut(effect=None, relation=rel, flipped=False, dropped=True, drop_reason=msg),
            flags=(Flag(FlagCode.PALINDROMIC_DROPPED, {"variant_id": effect.variant_id, "reason": msg}),),
            provenance=Provenance(
                claim_id=entry.id,
                function="enter_core.meta.harmonise.harmonise_alleles",
                params={"ref_ea": rea_u, "ref_oa": roa_u, "on_ambiguous": on_ambiguous},
                rubric=entry.to_rubric(),
            ),
            schema="enter_core/harmonise@1",
        )

    flipped = False
    if rel in (AlleleRelation.IDENTICAL, AlleleRelation.STRAND_FLIP):
        flipped = False
    elif rel in (AlleleRelation.SWAPPED, AlleleRelation.STRAND_FLIP_SWAPPED):
        flipped = True
    elif rel is AlleleRelation.PALINDROMIC:
        if effect.eaf_kind is not EAFKind.EAF or ref_eaf_kind is not EAFKind.EAF:
            return _drop_or_raise("Palindromic SNP requires EAFKind.EAF on both effect and reference (MAF rejected).")
        if effect.eaf is None or ref_eaf is None:
            return _drop_or_raise("Palindromic SNP requires non-null EAF on both effect and reference.")
        maf_eff = min(effect.eaf, 1.0 - effect.eaf)
        maf_ref = min(ref_eaf, 1.0 - ref_eaf)
        if maf_eff > palindromic_maf_threshold or maf_ref > palindromic_maf_threshold:
            return _drop_or_raise(
                f"Palindromic SNP MAF exceeds threshold {palindromic_maf_threshold}: eff={maf_eff:.3f}, ref={maf_ref:.3f}"
            )
        same_side = (effect.eaf < 0.5) == (ref_eaf < 0.5)
        flipped = not same_side

    new_beta = -effect.beta if flipped else effect.beta
    new_eaf = (
        (1.0 - effect.eaf)
        if (flipped and effect.eaf is not None and effect.eaf_kind is EAFKind.EAF)
        else effect.eaf
    )
    aligned = replace(
        effect,
        effect_allele=rea_u,
        other_allele=roa_u,
        beta=new_beta,
        eaf=new_eaf,
    )
    return Result(
        value=HarmoniseOut(effect=aligned, relation=rel, flipped=flipped, dropped=False),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.meta.harmonise.harmonise_alleles",
            params={"ref_ea": rea_u, "ref_oa": roa_u, "palindromic_maf_threshold": palindromic_maf_threshold},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/harmonise@1",
    )

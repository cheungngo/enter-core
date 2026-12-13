"""Matched-SNP-pair cross-ancestry LD decoupling and structural quarantine rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MatchedPairLDOut:
    """Matched-SNP-pair cross-ancestry LD summary and structural quarantine tier."""

    snp_pair: tuple[str, str]
    r2_eur: float
    r2_afr: float
    r2_eas: float
    decoupling_index: float
    eps_op: float
    inverted_ld_flag: bool
    quarantined: bool
    classification: str


def compute_matched_pair_r2(
    ld_matrix: np.ndarray,
    snp_ids: Sequence[str],
    snp_a: str,
    snp_b: str,
) -> float:
    """Extract squared correlation r^2 for an exact (snp_a, snp_b) pair from an LD matrix.

    Enforces apples-to-apples SNP-pair comparison across ancestries rather than mixing
    window-mean EUR r^2 with lead-pair AFR/EAS r^2.
    """
    idx_map = {s: i for i, s in enumerate(snp_ids)}
    if snp_a not in idx_map or snp_b not in idx_map:
        return float("nan")
    mat = np.asarray(ld_matrix, dtype=np.float64)
    ia = idx_map[snp_a]
    ib = idx_map[snp_b]
    val = float(mat[ia, ib])
    if not math.isfinite(val):
        return float("nan")
    return float(min(1.0, max(0.0, val * val)))


def classify_cross_ancestry_ld_decoupling(
    *,
    snp_pair: tuple[str, str],
    r2_eur: float,
    r2_afr: float,
    r2_eas: float = float("nan"),
    eps_op: float = 0.0,
    is_mhc: bool = False,
    min_eur_r2: float = 0.05,
    high_decoupling_threshold: float = 0.40,
    mhc_eps_op_threshold: float = 0.50,
) -> MatchedPairLDOut:
    """Classify cross-ancestry LD decoupling with MHC and inverted-LD quarantine gates."""
    if not (math.isfinite(r2_eur) and math.isfinite(r2_afr)) or r2_eur < min_eur_r2:
        return MatchedPairLDOut(
            snp_pair=snp_pair,
            r2_eur=float(r2_eur),
            r2_afr=float(r2_afr),
            r2_eas=float(r2_eas),
            decoupling_index=float("nan"),
            eps_op=float(eps_op),
            inverted_ld_flag=False,
            quarantined=True,
            classification="UNIDENTIFIED_LOW_EUR_LD",
        )

    decoup = float(1.0 - (r2_afr / r2_eur))
    inverted = bool(r2_afr > r2_eur)

    if is_mhc and math.isfinite(eps_op) and eps_op > mhc_eps_op_threshold:
        cls = "MHC_EPS_OP_QUARANTINED"
        quarantined = True
    elif inverted:
        cls = "COMPLEX_HAPLOTYPE_QUARANTINED"
        quarantined = True
    elif decoup >= high_decoupling_threshold:
        cls = "HIGH_AFR_DECOUPLING"
        quarantined = False
    else:
        cls = "MODERATE_OR_CONCORDANT_LD"
        quarantined = False

    return MatchedPairLDOut(
        snp_pair=snp_pair,
        r2_eur=float(r2_eur),
        r2_afr=float(r2_afr),
        r2_eas=float(r2_eas),
        decoupling_index=round(decoup, 4),
        eps_op=float(eps_op),
        inverted_ld_flag=inverted,
        quarantined=quarantined,
        classification=cls,
    )

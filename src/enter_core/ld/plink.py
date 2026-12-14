"""Pure-numpy PLINK 1.9 allele-aligned LD engine, Kriging angular discrepancy & panel LD difference — Layer 2.

Implements EC-009 through EC-016, EC-027 through EC-043, EC-028, ADR-010, ADR-011, and ADR-024:
- Compact retained-variant LD matrix (unobserved LD != zero LD; no silent identity padding).
- Explicit separation of raw observed LD and optional regularized LD with conditioning report.
- Ceiling call-rate threshold, duplicate BIM policy, incomplete allele detection, per-variant audit.
- Full-precision Kriging directional discrepancy (renamed from eps_op with compatibility alias).
- Domain-validated relative_ld_difference (generalizing afr_ld_decoupling_index).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason

_DNA_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


class AlignmentStatus(str, Enum):
    """Canonical allele harmonization disposition across all Enter repositories (EC-029)."""

    EXACT = "exact"
    SWAPPED = "swapped"
    COMPLEMENT = "complement"
    COMPLEMENT_SWAPPED = "complement_swapped"
    PALINDROMIC_UNRESOLVED = "palindromic_unresolved"
    ALLELE_SET_MISMATCH = "allele_set_mismatch"
    REFERENCE_BUILD_MISMATCH = "reference_build_mismatch"
    MISSING_ALLELE = "missing_allele"
    DUPLICATE_VARIANT = "duplicate_variant"


@dataclass(frozen=True, slots=True)
class VariantKey:
    """Canonical coordinate + allele variant key (EC-028)."""

    genome_build: str
    chromosome: str
    position: int
    reference_allele: str
    alternate_allele: str


@dataclass(frozen=True, slots=True)
class VariantReadAudit:
    """Per-variant audit trail from PLINK binary reading and allele alignment (EC-030)."""

    variant_id: str
    source_index: int | None
    read_status: str
    alignment_status: str
    n_samples: int | None
    n_observed: int | None
    call_rate: Lifted[float]
    retained: bool
    exclusion_reason: str | None


@dataclass(frozen=True, slots=True)
class LDConditioningReport:
    """Numerical conditioning comparison between raw observed LD and regularized LD (EC-036, EC-037)."""

    minimum_eigenvalue_raw: float
    minimum_eigenvalue_final: float
    effective_rank_raw: float
    effective_rank_final: float
    condition_number_raw: Lifted[float]
    condition_number_final: Lifted[float]
    frobenius_change: float
    operator_norm_change: float
    eigenvalue_floor: float | None
    regularization_applied: bool


@dataclass(frozen=True)
class PlinkLDOut:
    """Result of reading an allele-aligned signed LD matrix from PLINK 1.9 binary files.

    By default ``ld_matrix`` is compact over ``retained_rsids`` so unobserved variants are
    never represented as having zero LD with observed variants (EC-009). ``raw_ld_matrix``
    always preserves the unregularized observed genotype correlation matrix (EC-011).
    """

    ld_matrix: np.ndarray | None
    n_matched: int
    n_aligned: int
    n_flipped: int
    n_dropped_ambig: int
    align_mode: str
    mean_missing_rate: float | None = None
    bar_increment: int = BAR_INCREMENT
    mean_missing_rate_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    retained_rsids: tuple[str, ...] = ()
    retained_positions: tuple[int, ...] = ()
    raw_ld_matrix: np.ndarray | None = None
    conditioning: LDConditioningReport | None = None
    variant_audits: tuple[VariantReadAudit, ...] = ()


@dataclass(frozen=True)
class CoupledKrigingOut:
    """Global vs. LD-coupled Schur-Kriging angular discrepancy audit (EC-016, EC-040).

    Computes the normalized directional discrepancy d = sqrt((1 - cos(theta)) / 2)
    between observed Z and leave-one-out conditional prediction z_pred. This is a
    directional prediction diagnostic, NOT the matrix operator-norm error ||R_hat - R||_op.
    """

    eps_op_global: float | None
    eps_op_coupled: float | None
    n_coupled: int
    r_threshold: float
    eps_op_global_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    eps_op_coupled_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    bar_increment: int = BAR_INCREMENT
    quantity_kind: str = "kriging_angular_discrepancy"


def align_alleles_detailed(ea: str, nea: str, a1: str, a2: str) -> tuple[int, AlignmentStatus]:
    """Align summary-stat ``(ea, nea)`` to PLINK ``.bim (a1, a2)`` with full disposition status."""
    e1, e2 = str(ea).strip().upper(), str(nea).strip().upper()
    b1, b2 = str(a1).strip().upper(), str(a2).strip().upper()
    if not (e1 and e2 and b1 and b2) or e1 in ("NAN", "NONE") or e2 in ("NAN", "NONE"):
        return 0, AlignmentStatus.MISSING_ALLELE
    is_pal = {b1, b2} in ({"A", "T"}, {"C", "G"})
    if is_pal and {e1, e2} == {b1, b2}:
        return 0, AlignmentStatus.PALINDROMIC_UNRESOLVED
    if e1 == b1 and e2 == b2:
        return 1, AlignmentStatus.EXACT
    if e1 == b2 and e2 == b1:
        return -1, AlignmentStatus.SWAPPED
    if not is_pal and e1 in _DNA_COMP and e2 in _DNA_COMP:
        c1, c2 = _DNA_COMP[e1], _DNA_COMP[e2]
        if c1 == b1 and c2 == b2:
            return 1, AlignmentStatus.COMPLEMENT
        if c1 == b2 and c2 == b1:
            return -1, AlignmentStatus.COMPLEMENT_SWAPPED
    return 0, AlignmentStatus.ALLELE_SET_MISMATCH


def align_allele_sign(ea: str, nea: str, a1: str, a2: str) -> int:
    """Align summary-stat ``(ea, nea)`` to PLINK ``.bim (a1, a2)`` returning +1, -1, or 0."""
    sgn, _ = align_alleles_detailed(ea, nea, a1, a2)
    return sgn


def _kriging_discrepancy_lifted(R: np.ndarray, z: np.ndarray, rho_shrink: float = 0.05) -> Lifted[float]:
    """Ridge-regularized Schur-complement conditional Kriging directional discrepancy (full float64)."""
    p = len(z)
    if p < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(R))):
        return Lifted.missing(MissingReason.NON_FINITE)
    z_norm = float(np.linalg.norm(z))
    if z_norm < 1e-8:
        return Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)

    R_sym = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
    R_s = (1.0 - rho_shrink) * R_sym + rho_shrink * np.eye(p, dtype=np.float64)
    eigv, eigc = np.linalg.eigh(R_s)
    eigv_pos = np.maximum(eigv, max(rho_shrink * 0.5, 1e-4))
    P = eigc @ np.diag(1.0 / eigv_pos) @ eigc.T
    P_diag = np.maximum(np.diag(P), 1e-12)
    z_pred = z - (P @ z) / P_diag

    denom = float(np.linalg.norm(z_pred))
    if denom < 1e-8 or not math.isfinite(denom):
        return Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
    z_pred_scaled = z_pred * (z_norm / denom)
    val = float(np.linalg.norm(z - z_pred_scaled) / (2.0 * z_norm))
    return Lifted.of(val)


@claim("LD.KRIGING_COUPLED")
def kriging_ld_eps_op_coupled(
    R: np.ndarray,
    z: np.ndarray,
    *,
    r_thr: float = 0.10,
    rho_shrink: float = 0.05,
) -> CoupledKrigingOut:
    """Compute global and LD-coupled Schur-Kriging angular discrepancy (compatibility name for kriging_angular_discrepancy)."""
    R_arr = np.asarray(R, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    eps_global_l = _kriging_discrepancy_lifted(R_arr, z_arr, rho_shrink=rho_shrink)
    eps_global_f = None if eps_global_l.is_missing else eps_global_l.unwrap()

    p = len(z_arr)
    if p < 2 or not (np.all(np.isfinite(z_arr)) and np.all(np.isfinite(R_arr))):
        miss_c = Lifted.missing(MissingReason.UNDERPOWERED if p < 2 else MissingReason.NON_FINITE)
        return CoupledKrigingOut(eps_global_f, None, 0, r_thr, eps_global_l, miss_c)

    R_off = np.abs(R_arr.copy())
    np.fill_diagonal(R_off, 0.0)
    coupled = np.where(np.max(R_off, axis=1) >= r_thr)[0]
    if coupled.size < 2:
        miss_c = Lifted.missing(MissingReason.UNDERPOWERED)
        return CoupledKrigingOut(eps_global_f, None, int(coupled.size), r_thr, eps_global_l, miss_c)

    eps_coup_l = _kriging_discrepancy_lifted(R_arr[np.ix_(coupled, coupled)], z_arr[coupled], rho_shrink=rho_shrink)
    eps_coup_f = None if eps_coup_l.is_missing else eps_coup_l.unwrap()
    return CoupledKrigingOut(eps_global_f, eps_coup_f, int(coupled.size), r_thr, eps_global_l, eps_coup_l)


# Canonical non-misleading aliases (EC-016, EC-040)
kriging_angular_discrepancy = kriging_ld_eps_op_coupled
conditional_prediction_discrepancy = kriging_ld_eps_op_coupled


def relative_ld_difference(
    reference_r2: float,
    comparison_r2: float,
    *,
    min_reference_r2: float = 0.05,
) -> Lifted[float]:
    """Compute ``1 - comparison_r2 / reference_r2`` with strict [0, 1] domain validation (EC-042, EC-043)."""
    if not (math.isfinite(reference_r2) and math.isfinite(comparison_r2) and math.isfinite(min_reference_r2)):
        return Lifted.missing(MissingReason.NON_FINITE)
    if not (0.0 <= reference_r2 <= 1.0) or not (0.0 <= comparison_r2 <= 1.0):
        return Lifted.missing(MissingReason.INCOMPATIBLE_DOMAIN)
    if min_reference_r2 <= 0.0 or min_reference_r2 > 1.0:
        return Lifted.missing(MissingReason.INVALID_INPUT)
    if reference_r2 < min_reference_r2:
        return Lifted.missing(MissingReason.UNDERPOWERED)
    return Lifted.of(float(1.0 - comparison_r2 / reference_r2))


@claim("LD.AFR_DECOUPLING")
def afr_ld_decoupling_index(r2_eur: float, r2_afr: float, *, min_eur_r2: float = 0.05) -> Lifted[float]:
    """Quantify cross-ancestry LD collapse from EUR to AFR: ``1 - r2_AFR / r2_EUR`` (full float64)."""
    return relative_ld_difference(r2_eur, r2_afr, min_reference_r2=min_eur_r2)


def _conditioning_report(C_raw: np.ndarray, C_final: np.ndarray, *, eig_floor: float | None, reg_applied: bool) -> LDConditioningReport:
    ev_raw = np.linalg.eigvalsh(0.5 * (C_raw + C_raw.T))
    ev_fin = np.linalg.eigvalsh(0.5 * (C_final + C_final.T))
    pos_raw = ev_raw[ev_raw > 1e-12]
    pos_fin = ev_fin[ev_fin > 1e-12]

    def _eff_rank(ev: np.ndarray) -> float:
        if ev.size == 0:
            return 0.0
        p = ev / float(np.sum(ev))
        return float(math.exp(-float(np.sum(p * np.log(p)))))

    cond_raw = (
        Lifted.of(float(ev_raw[-1] / ev_raw[0]))
        if ev_raw[0] > 1e-12
        else Lifted.missing(MissingReason.RANK_DEFICIENT)
    )
    cond_fin = (
        Lifted.of(float(ev_fin[-1] / ev_fin[0]))
        if ev_fin[0] > 1e-12
        else Lifted.missing(MissingReason.RANK_DEFICIENT)
    )
    diff = C_final - C_raw
    frob = float(np.linalg.norm(diff, ord="fro"))
    op_norm = float(np.linalg.norm(diff, ord=2))
    return LDConditioningReport(
        minimum_eigenvalue_raw=float(ev_raw[0]),
        minimum_eigenvalue_final=float(ev_fin[0]),
        effective_rank_raw=_eff_rank(pos_raw),
        effective_rank_final=_eff_rank(pos_fin),
        condition_number_raw=cond_raw,
        condition_number_final=cond_fin,
        frobenius_change=frob,
        operator_norm_change=op_norm,
        eigenvalue_floor=eig_floor,
        regularization_applied=reg_applied,
    )


@claim("LD.PLINK_ALIGNED")
def read_plink_ld_matrix(
    plink_prefix: Path | str,
    rsids: Sequence[str],
    *,
    z_vec: np.ndarray | None = None,
    ea_vec: Sequence[str] | None = None,
    nea_vec: Sequence[str] | None = None,
    min_call_rate: float = 0.80,
    allow_z_fallback: bool = False,
    regularize: bool = False,
    eigenvalue_floor: float = 1e-3,
    duplicate_policy: Literal["reject", "first"] = "reject",
) -> PlinkLDOut:
    """Pure-numpy PLINK 1.9 ``.bed/.bim/.fam`` allele-aligned signed LD matrix reader.

    Returns a compact LD matrix over ``retained_rsids`` (never identity-padding unobserved
    variants; EC-009), preserves ``raw_ld_matrix`` separately from optional regularization
    (EC-011), uses exact ceiling call-rate checks (EC-013), rejects duplicate BIM IDs by
    default (EC-014), detects incomplete allele metadata (EC-015), and marks missing rate
    unavailable on failed reads (EC-012).
    """
    pref = Path(plink_prefix)
    bed_p, bim_p, fam_p = Path(f"{pref}.bed"), Path(f"{pref}.bim"), Path(f"{pref}.fam")
    if not (bed_p.exists() and bim_p.exists() and fam_p.exists()):
        return PlinkLDOut(None, 0, 0, 0, 0, "FILES_MISSING", None, BAR_INCREMENT, Lifted.missing(MissingReason.INPUT_MISSING))

    if (ea_vec is None) != (nea_vec is None):
        return PlinkLDOut(None, 0, 0, 0, 0, "INCOMPLETE_ALLELE_METADATA", None, BAR_INCREMENT, Lifted.missing(MissingReason.INVALID_INPUT))
    if ea_vec is not None and nea_vec is not None and (len(ea_vec) != len(rsids) or len(nea_vec) != len(rsids)):
        return PlinkLDOut(None, 0, 0, 0, 0, "INCOMPLETE_ALLELE_METADATA", None, BAR_INCREMENT, Lifted.missing(MissingReason.INVALID_INPUT))

    with open(fam_p, "r", encoding="utf-8", errors="ignore") as fh:
        n_samples = sum(1 for ln in fh if ln.strip())
    if n_samples < 20:
        return PlinkLDOut(None, 0, 0, 0, 0, "INSUFFICIENT_SAMPLES", None, BAR_INCREMENT, Lifted.missing(MissingReason.UNDERPOWERED))

    target_set = set(rsids)
    bim_hits: dict[str, tuple[int, str, str]] = {}
    dup_ids: set[str] = set()
    with open(bim_p, "r", encoding="utf-8", errors="ignore") as fh:
        for idx_line, ln in enumerate(fh):
            parts = ln.split()
            if len(parts) >= 6 and parts[1] in target_set:
                rid = parts[1]
                if rid in bim_hits:
                    dup_ids.add(rid)
                    if duplicate_policy == "reject":
                        return PlinkLDOut(
                            None, len(bim_hits), 0, 0, 0, "DUPLICATE_BIM_IDENTIFIER",
                            None, BAR_INCREMENT, Lifted.missing(MissingReason.INVALID_INPUT),
                        )
                else:
                    bim_hits[rid] = (idx_line, parts[4].upper(), parts[5].upper())

    matched_pos = [i for i, rs in enumerate(rsids) if rs in bim_hits]
    if len(matched_pos) < 3:
        return PlinkLDOut(None, len(matched_pos), 0, 0, 0, "FEWER_THAN_3_MATCHED", None, BAR_INCREMENT, Lifted.missing(MissingReason.UNDERPOWERED))

    has_alleles = ea_vec is not None and nea_vec is not None
    bytes_per_snp = (n_samples + 3) // 4
    min_obs_required = max(20, int(math.ceil(min_call_rate * n_samples)))
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    unit_rows: list[np.ndarray] = []
    valid_pos: list[int] = []
    retained_rsids: list[str] = []
    miss_rates: list[float] = []
    audits: list[VariantReadAudit] = []
    n_flipped = 0
    n_dropped = 0

    with open(bed_p, "rb") as fb:
        magic = fb.read(3)
        if len(magic) < 3 or magic[0] != 0x6C or magic[1] != 0x1B or magic[2] != 0x01:
            return PlinkLDOut(None, len(matched_pos), 0, 0, 0, "INVALID_BED_MAGIC", None, BAR_INCREMENT, Lifted.missing(MissingReason.INVALID_INPUT))

        for pos, rsid in enumerate(rsids):
            if rsid not in bim_hits:
                audits.append(
                    VariantReadAudit(
                        variant_id=str(rsid),
                        source_index=None,
                        read_status="VARIANT_NOT_FOUND",
                        alignment_status="not_evaluated",
                        n_samples=n_samples,
                        n_observed=None,
                        call_rate=Lifted.missing(MissingReason.VARIANT_NOT_FOUND),
                        retained=False,
                        exclusion_reason="VARIANT_NOT_FOUND",
                    )
                )
                continue

            snp_idx, bim_a1, bim_a2 = bim_hits[rsid]
            sgn = 1.0
            al_status = "raw_plink_a1"
            if has_alleles and ea_vec is not None and nea_vec is not None:
                a_sgn, st = align_alleles_detailed(ea_vec[pos], nea_vec[pos], bim_a1, bim_a2)
                al_status = st.value
                if a_sgn == 0:
                    n_dropped += 1
                    audits.append(
                        VariantReadAudit(
                            variant_id=str(rsid),
                            source_index=snp_idx,
                            read_status="SKIPPED_ALIGNMENT",
                            alignment_status=al_status,
                            n_samples=n_samples,
                            n_observed=None,
                            call_rate=Lifted.missing(MissingReason.ALLELE_UNRESOLVED),
                            retained=False,
                            exclusion_reason=al_status,
                        )
                    )
                    continue
                if a_sgn == -1:
                    n_flipped += 1
                sgn = float(a_sgn)

            fb.seek(3 + snp_idx * bytes_per_snp)
            raw = np.frombuffer(fb.read(bytes_per_snp), dtype=np.uint8)
            if len(raw) < bytes_per_snp:
                audits.append(
                    VariantReadAudit(
                        variant_id=str(rsid),
                        source_index=snp_idx,
                        read_status="BINARY_RECORD_INCOMPLETE",
                        alignment_status=al_status,
                        n_samples=n_samples,
                        n_observed=None,
                        call_rate=Lifted.missing(MissingReason.INVALID_INPUT),
                        retained=False,
                        exclusion_reason="BINARY_RECORD_INCOMPLETE",
                    )
                )
                continue

            codes = np.empty(bytes_per_snp * 4, dtype=np.uint8)
            codes[0::4] = raw & 0x03
            codes[1::4] = (raw >> 2) & 0x03
            codes[2::4] = (raw >> 4) & 0x03
            codes[3::4] = (raw >> 6) & 0x03
            g = lut[codes[:n_samples]]
            fin = np.isfinite(g)
            n_fin = int(np.sum(fin))
            call_rate_val = float(n_fin / n_samples)
            if n_fin < min_obs_required:
                audits.append(
                    VariantReadAudit(
                        variant_id=str(rsid),
                        source_index=snp_idx,
                        read_status="VARIANT_LOW_CALL_RATE",
                        alignment_status=al_status,
                        n_samples=n_samples,
                        n_observed=n_fin,
                        call_rate=Lifted.of(call_rate_val),
                        retained=False,
                        exclusion_reason="VARIANT_LOW_CALL_RATE",
                    )
                )
                continue

            mu = float(np.mean(g[fin]))
            centered = sgn * (np.where(fin, g, mu) - mu)
            norm = float(np.linalg.norm(centered))
            if norm <= 1e-6:
                audits.append(
                    VariantReadAudit(
                        variant_id=str(rsid),
                        source_index=snp_idx,
                        read_status="VARIANT_MONOMORPHIC",
                        alignment_status=al_status,
                        n_samples=n_samples,
                        n_observed=n_fin,
                        call_rate=Lifted.of(call_rate_val),
                        retained=False,
                        exclusion_reason="VARIANT_MONOMORPHIC",
                    )
                )
                continue

            unit_rows.append(centered / norm)
            valid_pos.append(pos)
            retained_rsids.append(str(rsid))
            miss_rates.append(float(1.0 - call_rate_val))
            audits.append(
                VariantReadAudit(
                    variant_id=str(rsid),
                    source_index=snp_idx,
                    read_status="OK",
                    alignment_status=al_status,
                    n_samples=n_samples,
                    n_observed=n_fin,
                    call_rate=Lifted.of(call_rate_val),
                    retained=True,
                    exclusion_reason=None,
                )
            )

    if len(valid_pos) < 3:
        return PlinkLDOut(
            None, len(matched_pos), len(valid_pos), n_flipped, n_dropped, "FEWER_THAN_3_VALID",
            None, BAR_INCREMENT, Lifted.missing(MissingReason.UNDERPOWERED),
            tuple(retained_rsids), tuple(valid_pos), None, None, tuple(audits),
        )

    Z = np.vstack(unit_rows)
    C = np.clip(Z @ Z.T, -1.0, 1.0)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)

    if has_alleles:
        align_mode = "ALLELE_EXACT"
    elif allow_z_fallback and z_vec is not None and len(z_vec) == len(rsids):
        z_sub = np.asarray(z_vec, dtype=np.float64)[valid_pos]
        lead_i = int(np.argmax(np.abs(z_sub)))
        flips = np.ones(len(valid_pos), dtype=np.float64)
        for j in range(len(valid_pos)):
            if j != lead_i and abs(C[lead_i, j]) >= 0.25 and (C[lead_i, j] * z_sub[lead_i] * z_sub[j] < 0.0):
                flips[j] = -1.0
        n_fl = int(np.sum(flips < 0))
        if n_fl > 0:
            C = C * np.outer(flips, flips)
            n_flipped = n_fl
        align_mode = "KRIGING_Z_SIGN_ALIGNED"
    else:
        align_mode = "RAW_PLINK_A1"

    C_raw = C.copy()
    if regularize:
        eigv, eigc = np.linalg.eigh(0.5 * (C_raw + C_raw.T))
        R_final = eigc @ np.diag(np.maximum(eigv, eigenvalue_floor)) @ eigc.T
        d_norm = np.sqrt(np.maximum(np.diag(R_final), 1e-12))
        R_final = R_final / np.outer(d_norm, d_norm)
        np.fill_diagonal(R_final, 1.0)
        cond_rep = _conditioning_report(C_raw, R_final, eig_floor=eigenvalue_floor, reg_applied=True)
    else:
        R_final = C_raw.copy()
        cond_rep = _conditioning_report(C_raw, R_final, eig_floor=None, reg_applied=False)

    C_raw.setflags(write=False)
    R_final.setflags(write=False)
    mean_miss_val = float(np.mean(miss_rates))
    return PlinkLDOut(
        ld_matrix=R_final,
        n_matched=len(matched_pos),
        n_aligned=len(valid_pos),
        n_flipped=n_flipped,
        n_dropped_ambig=n_dropped,
        align_mode=align_mode,
        mean_missing_rate=mean_miss_val,
        bar_increment=BAR_INCREMENT,
        mean_missing_rate_lifted=Lifted.of(mean_miss_val),
        retained_rsids=tuple(retained_rsids),
        retained_positions=tuple(valid_pos),
        raw_ld_matrix=C_raw,
        conditioning=cond_rep,
        variant_audits=tuple(audits),
    )

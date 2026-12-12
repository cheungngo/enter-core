"""Pure-numpy PLINK 1.9 allele-aligned LD engine, Schur-Kriging eps_op & AFR decoupling — Layer 2.

Promoted from Study 086SvCp2 v5.0 and Study 086SvE v4.0 (package provenance only).
v0.5.0: Ridge-regularized Schur-complement conditional Kriging (P2-GramRate-ST),
fail-closed Lifted missingness (no 0.0 coercion), genotype missingness reporting,
and opt-in Z-sign fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason

_DNA_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


@dataclass(frozen=True)
class PlinkLDOut:
    """Result of reading an allele-aligned signed LD matrix from PLINK 1.9 binary files."""

    ld_matrix: np.ndarray | None
    n_matched: int
    n_aligned: int
    n_flipped: int
    n_dropped_ambig: int
    align_mode: str
    mean_missing_rate: float = 0.0
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class CoupledKrigingOut:
    """Global vs. LD-coupled Schur-Kriging LD mismatch audit.

    When degenerate (p < 2, non-finite Z, or < 2 LD-coupled SNPs), the raw float
    field is ``None`` (never ``0.0``) and the corresponding ``*_lifted`` field
    carries ``Lifted.missing(MissingReason.UNDERPOWERED | NON_FINITE)``.
    """

    eps_op_global: float | None
    eps_op_coupled: float | None
    n_coupled: int
    r_threshold: float
    eps_op_global_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    eps_op_coupled_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    bar_increment: int = BAR_INCREMENT


def align_allele_sign(ea: str, nea: str, a1: str, a2: str) -> int:
    """Align summary-stat ``(ea, nea)`` to PLINK ``.bim (a1, a2)`` counting ``A1``.

    Returns ``+1`` on exact match, ``-1`` on swapped alleles, ``+1/-1`` on non-palindromic
    complement strand flip, and ``0`` on incompatible or missing alleles (strict drop).
    """
    e1, e2 = str(ea).strip().upper(), str(nea).strip().upper()
    b1, b2 = str(a1).strip().upper(), str(a2).strip().upper()
    if not (e1 and e2 and b1 and b2) or e1 == "NAN" or e2 == "NAN":
        return 0
    if e1 == b1 and e2 == b2:
        return 1
    if e1 == b2 and e2 == b1:
        return -1
    is_pal = {b1, b2} in ({"A", "T"}, {"C", "G"})
    if not is_pal and e1 in _DNA_COMP and e2 in _DNA_COMP:
        c1, c2 = _DNA_COMP[e1], _DNA_COMP[e2]
        if c1 == b1 and c2 == b2:
            return 1
        if c1 == b2 and c2 == b1:
            return -1
    return 0


def _kriging_eps_op_lifted(R: np.ndarray, z: np.ndarray, rho_shrink: float = 0.05) -> Lifted[float]:
    """Ridge-regularized Schur-complement conditional Kriging mismatch (P2-GramRate-ST).

    Uses the exact leave-one-out precision identity:
      z_pred_i = z_i - (P z)_i / P_{ii},   where P = ((1 - rho) R + rho I)^{-1}.
    Returns ``Lifted.missing`` instead of ``0.0`` on degenerate inputs.
    """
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
    # Enforce strict positive definiteness (P2-GramRate-ST Gram positivity)
    eigv, eigc = np.linalg.eigh(R_s)
    eigv_pos = np.maximum(eigv, max(rho_shrink * 0.5, 1e-4))
    P = eigc @ np.diag(1.0 / eigv_pos) @ eigc.T
    P_diag = np.maximum(np.diag(P), 1e-12)
    z_pred = z - (P @ z) / P_diag

    denom = float(np.linalg.norm(z_pred))
    if denom < 1e-8 or not math.isfinite(denom):
        return Lifted.missing(MissingReason.DEGENERATE_GEOMETRY)
    z_pred_scaled = z_pred * (z_norm / denom)
    val = round(float(np.linalg.norm(z - z_pred_scaled) / (2.0 * z_norm)), 4)
    return Lifted.of(val)


@claim("LD.KRIGING_COUPLED")
def kriging_ld_eps_op_coupled(
    R: np.ndarray,
    z: np.ndarray,
    *,
    r_thr: float = 0.10,
    rho_shrink: float = 0.05,
) -> CoupledKrigingOut:
    """Compute both global and LD-coupled Schur-Kriging ``eps_op`` (``max_{j!=i} |R_ij| >= r_thr``)."""
    R_arr = np.asarray(R, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    eps_global_l = _kriging_eps_op_lifted(R_arr, z_arr, rho_shrink=rho_shrink)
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

    eps_coup_l = _kriging_eps_op_lifted(R_arr[np.ix_(coupled, coupled)], z_arr[coupled], rho_shrink=rho_shrink)
    eps_coup_f = None if eps_coup_l.is_missing else eps_coup_l.unwrap()
    return CoupledKrigingOut(eps_global_f, eps_coup_f, int(coupled.size), r_thr, eps_global_l, eps_coup_l)


@claim("LD.AFR_DECOUPLING")
def afr_ld_decoupling_index(r2_eur: float, r2_afr: float, *, min_eur_r2: float = 0.05) -> Lifted[float]:
    """Quantify cross-ancestry LD collapse from EUR to AFR: ``1 - r2_AFR / r2_EUR``."""
    if not (math.isfinite(r2_eur) and math.isfinite(r2_afr)):
        return Lifted.missing(MissingReason.NOT_EVALUATED)
    if r2_eur < min_eur_r2:
        return Lifted.missing(MissingReason.NOT_EVALUATED)
    return Lifted.of(round(float(1.0 - r2_afr / r2_eur), 4))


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
) -> PlinkLDOut:
    """Pure-numpy PLINK 1.9 ``.bed/.bim/.fam`` allele-aligned signed LD matrix reader.

    Reports ``mean_missing_rate`` across retained SNPs. Z-sign fallback is disabled
    by default (``allow_z_fallback=False``) to avoid masking real allele-swap errors.
    """
    pref = Path(plink_prefix)
    bed_p, bim_p, fam_p = Path(f"{pref}.bed"), Path(f"{pref}.bim"), Path(f"{pref}.fam")
    if not (bed_p.exists() and bim_p.exists() and fam_p.exists()):
        return PlinkLDOut(None, 0, 0, 0, 0, "FILES_MISSING")

    with open(fam_p, "r", encoding="utf-8", errors="ignore") as fh:
        n_samples = sum(1 for ln in fh if ln.strip())
    if n_samples < 20:
        return PlinkLDOut(None, 0, 0, 0, 0, "INSUFFICIENT_SAMPLES")

    target_set = set(rsids)
    bim_hits: dict[str, tuple[int, str, str]] = {}
    with open(bim_p, "r", encoding="utf-8", errors="ignore") as fh:
        for idx_line, ln in enumerate(fh):
            parts = ln.split()
            if len(parts) >= 6 and parts[1] in target_set and parts[1] not in bim_hits:
                bim_hits[parts[1]] = (idx_line, parts[4].upper(), parts[5].upper())
                if len(bim_hits) == len(target_set):
                    break

    matched_pos = [i for i, rs in enumerate(rsids) if rs in bim_hits]
    if len(matched_pos) < 3:
        return PlinkLDOut(None, len(matched_pos), 0, 0, 0, "FEWER_THAN_3_MATCHED")

    has_alleles = (
        ea_vec is not None
        and nea_vec is not None
        and len(ea_vec) == len(rsids)
        and len(nea_vec) == len(rsids)
        and any(str(x).strip().upper() in ("A", "C", "G", "T") for x in ea_vec)
    )

    bytes_per_snp = (n_samples + 3) // 4
    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    unit_rows: list[np.ndarray] = []
    valid_pos: list[int] = []
    miss_rates: list[float] = []
    n_flipped = 0
    n_dropped = 0

    with open(bed_p, "rb") as fb:
        magic = fb.read(3)
        if len(magic) < 3 or magic[0] != 0x6C or magic[1] != 0x1B or magic[2] != 0x01:
            return PlinkLDOut(None, len(matched_pos), 0, 0, 0, "INVALID_BED_MAGIC")
        for pos in matched_pos:
            snp_idx, bim_a1, bim_a2 = bim_hits[rsids[pos]]
            sgn = 1.0
            if has_alleles and ea_vec is not None and nea_vec is not None:
                a_sgn = align_allele_sign(ea_vec[pos], nea_vec[pos], bim_a1, bim_a2)
                if a_sgn == 0:
                    n_dropped += 1
                    continue
                if a_sgn == -1:
                    n_flipped += 1
                sgn = float(a_sgn)
            fb.seek(3 + snp_idx * bytes_per_snp)
            raw = np.frombuffer(fb.read(bytes_per_snp), dtype=np.uint8)
            if len(raw) < bytes_per_snp:
                continue
            codes = np.empty(bytes_per_snp * 4, dtype=np.uint8)
            codes[0::4] = raw & 0x03
            codes[1::4] = (raw >> 2) & 0x03
            codes[2::4] = (raw >> 4) & 0x03
            codes[3::4] = (raw >> 6) & 0x03
            g = lut[codes[:n_samples]]
            fin = np.isfinite(g)
            n_fin = int(np.sum(fin))
            if n_fin < max(20, int(min_call_rate * n_samples)):
                continue
            mu = float(np.mean(g[fin]))
            centered = sgn * (np.where(fin, g, mu) - mu)
            norm = float(np.linalg.norm(centered))
            if norm <= 1e-6:
                continue
            unit_rows.append(centered / norm)
            valid_pos.append(pos)
            miss_rates.append(float(1.0 - n_fin / n_samples))

    if len(valid_pos) < 3:
        return PlinkLDOut(None, len(matched_pos), len(valid_pos), n_flipped, n_dropped, "FEWER_THAN_3_VALID")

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

    k = len(rsids)
    R = np.eye(k, dtype=np.float64)
    R[np.ix_(valid_pos, valid_pos)] = C
    eigv, eigc = np.linalg.eigh(0.5 * (R + R.T))
    R_psd = eigc @ np.diag(np.maximum(eigv, 1e-3)) @ eigc.T
    d_norm = np.sqrt(np.maximum(np.diag(R_psd), 1e-12))
    R_psd = R_psd / np.outer(d_norm, d_norm)
    np.fill_diagonal(R_psd, 1.0)
    mean_miss = round(float(np.mean(miss_rates)), 5) if miss_rates else 0.0
    return PlinkLDOut(R_psd, len(matched_pos), len(valid_pos), n_flipped, n_dropped, align_mode, mean_miss)

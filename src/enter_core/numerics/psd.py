"""Higham nearest correlation, PSD square root, spectral paving, and singularity guard.

Incorporates Higham (2002), Enter-TWAS thm:paving, and Oai239 signed-matrix singularity guard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class NearestCorrOut:
    matrix: np.ndarray
    frobenius_shift: float
    lambda_min_input: float
    lambda_min_output: float
    iterations: int
    converged: bool


@claim("NUMERICS.HIGHAM_PSD")
def nearest_correlation_higham(
    mat: np.ndarray,
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
    min_eig: float = 0.0,
) -> Result[NearestCorrOut]:
    """Higham (2002) alternating projections with Dykstra correction to nearest correlation matrix."""
    A = np.asarray(mat, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input matrix must be square 2D.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Input matrix contains non-finite entries.")
    A = 0.5 * (A + A.T)
    eig_in = np.linalg.eigvalsh(A)
    lam_min_in = float(eig_in[0])

    Y = A.copy()
    dS = np.zeros_like(A)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        R = Y - dS
        vals, vecs = np.linalg.eigh(R)
        vals_clipped = np.maximum(vals, min_eig)
        X = (vecs * vals_clipped) @ vecs.T
        X = 0.5 * (X + X.T)
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        diff = float(np.linalg.norm(Y_new - Y, ord="fro"))
        Y = Y_new
        if diff <= tol * max(1.0, float(np.linalg.norm(A, ord="fro"))):
            converged = True
            break

    # Final exact PSD check on symmetric Y
    vals_out, vecs_out = np.linalg.eigh(0.5 * (Y + Y.T))
    if vals_out[0] < min_eig:
        vals_out = np.maximum(vals_out, min_eig)
        Y = (vecs_out * vals_out) @ vecs_out.T
        d = np.sqrt(np.diag(Y))
        Y = Y / np.outer(d, d)
        Y = 0.5 * (Y + Y.T)
        np.fill_diagonal(Y, 1.0)
        vals_out = np.linalg.eigvalsh(Y)

    shift = float(np.linalg.norm(Y - A, ord="fro"))
    flags: list[Flag] = []
    if lam_min_in < -1e-12 or shift > 1e-10:
        flags.append(
            Flag(
                FlagCode.PSD_PROJECTED,
                {"lambda_min_input": lam_min_in, "frobenius_shift": shift},
            )
        )

    entry = nearest_correlation_higham.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=NearestCorrOut(
            matrix=Y,
            frobenius_shift=shift,
            lambda_min_input=lam_min_in,
            lambda_min_output=float(vals_out[0]),
            iterations=iters,
            converged=converged,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.psd.nearest_correlation_higham",
            params={"tol": tol, "max_iter": max_iter, "min_eig": min_eig},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/higham_psd@1",
    )


def psd_sqrt(mat: np.ndarray, *, tol: float = 1e-10) -> tuple[np.ndarray, tuple[Flag, ...]]:
    """Compute symmetric PSD square root with explicit flag if negative eigenvalues were clipped."""
    A = np.asarray(mat, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square 2D.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains non-finite values.")
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    lam_min = float(vals[0])
    flags: list[Flag] = []
    if lam_min < -tol:
        flags.append(Flag(FlagCode.PSD_PROJECTED, {"lambda_min": lam_min}))
    vals_pos = np.maximum(vals, 0.0)
    root = (vecs * np.sqrt(vals_pos)) @ vecs.T
    return 0.5 * (root + root.T), tuple(flags)


@dataclass(frozen=True, slots=True)
class SingularityGuardOut:
    is_safe: bool
    lambda_min: float
    lambda_max: float
    condition_number: float
    spectral_gap_ratio: float


@claim("NUMERICS.SINGULARITY_GUARD")
def signed_matrix_singularity_guard(
    mat: np.ndarray,
    *,
    min_eig_floor: float = 1e-6,
    max_cond: float = 1e6,
) -> Result[SingularityGuardOut]:
    """Oai239 signed-matrix singularity guard for ill-conditioned correlation frames."""
    A = np.asarray(mat, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square 2D.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains non-finite entries.")
    A = 0.5 * (A + A.T)
    eigs = np.linalg.eigvalsh(A)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    if lam_min <= 0.0:
        cond = float("inf")
        safe = False
        gap_ratio = 0.0
    else:
        cond = lam_max / lam_min
        safe = (lam_min >= min_eig_floor) and (cond <= max_cond)
        gap_ratio = lam_min / lam_max if lam_max > 0.0 else 0.0

    flags: list[Flag] = []
    if not safe:
        flags.append(
            Flag(
                FlagCode.SINGULARITY_GUARD_TRIGGERED,
                {
                    "lambda_min": lam_min,
                    "lambda_max": lam_max,
                    "condition_number": cond if np.isfinite(cond) else -1.0,
                },
            )
        )
    entry = signed_matrix_singularity_guard.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=SingularityGuardOut(
            is_safe=safe,
            lambda_min=lam_min,
            lambda_max=lam_max,
            condition_number=cond,
            spectral_gap_ratio=gap_ratio,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.psd.signed_matrix_singularity_guard",
            params={"min_eig_floor": min_eig_floor, "max_cond": max_cond},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/singularity_guard@1",
    )


@dataclass(frozen=True, slots=True)
class SpectralPavingOut:
    matrix: np.ndarray
    lambda_pave: float
    cond_before: float
    cond_after: float
    monotone_reduced: bool


@claim("NUMERICS.SPECTRAL_PAVING")
def spectral_paving_regularize(
    mat: np.ndarray,
    *,
    lambda_pave: float = 0.05,
) -> Result[SpectralPavingOut]:
    """Enter-TWAS thm:paving: convex shrinkage (1 - lambda)R + lambda*I with monotone condition-number reduction."""
    if not (0.0 < lambda_pave < 1.0):
        raise ValueError(f"lambda_pave must lie in (0, 1), got {lambda_pave}")
    A = np.asarray(mat, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square 2D.")
    A = 0.5 * (A + A.T)
    n = A.shape[0]
    eigs_before = np.linalg.eigvalsh(A)
    cond_before = float(eigs_before[-1] / eigs_before[0]) if eigs_before[0] > 0.0 else float("inf")

    paved = (1.0 - lambda_pave) * A + lambda_pave * np.eye(n, dtype=float)
    paved = 0.5 * (paved + paved.T)
    eigs_after = np.linalg.eigvalsh(paved)
    cond_after = float(eigs_after[-1] / eigs_after[0]) if eigs_after[0] > 0.0 else float("inf")
    monotone = cond_after <= cond_before + 1e-12

    entry = spectral_paving_regularize.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=SpectralPavingOut(
            matrix=paved,
            lambda_pave=lambda_pave,
            cond_before=cond_before,
            cond_after=cond_after,
            monotone_reduced=monotone,
        ),
        flags=(Flag(FlagCode.SPECTRAL_PAVED, {"lambda_pave": lambda_pave, "cond_after": cond_after}),),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.psd.spectral_paving_regularize",
            params={"lambda_pave": lambda_pave},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spectral_paving@1",
    )


@dataclass(frozen=True, slots=True)
class BlockRPavingOut:
    matrix: np.ndarray
    r_blocks: int
    off_block_frobenius_norm: float
    cond_before: float
    cond_after: float
    block_sizes: tuple[int, ...]


@claim("NUMERICS.BLOCK_R_PAVING")
def block_diagonal_r_paving(
    mat: np.ndarray,
    *,
    r_blocks: int = 2,
    lambda_pave: float = 0.02,
    block_boundaries: tuple[int, ...] | list[int] | None = None,
) -> Result[BlockRPavingOut]:
    """Oai300 Popa-Vaes / GRH-v9 block-diagonal r-paving with optional spectral shrinkage.

    Partitions indices into r_blocks contiguous blocks, zeroes cross-block entries (recording
    the dropped off-block Frobenius norm), and applies spectral paving within each block.
    """
    A = np.asarray(mat, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("Matrix must be non-empty square 2D.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains non-finite entries.")
    if r_blocks < 1 or r_blocks > A.shape[0]:
        raise ValueError(f"r_blocks must lie in [1, {A.shape[0]}], got {r_blocks}")
    if not (0.0 <= lambda_pave < 1.0):
        raise ValueError(f"lambda_pave must lie in [0, 1), got {lambda_pave}")

    A = 0.5 * (A + A.T)
    n = A.shape[0]
    eigs_b = np.linalg.eigvalsh(A)
    cond_b = float(eigs_b[-1] / eigs_b[0]) if eigs_b[0] > 0.0 else float("inf")

    if block_boundaries is not None:
        cuts = sorted(set(int(c) for c in block_boundaries if 0 < int(c) < n))
        splits = np.split(np.arange(n), cuts)
    else:
        splits = np.array_split(np.arange(n), r_blocks)
    paved = np.zeros_like(A)
    sizes: list[int] = []
    for idx in splits:
        if idx.size == 0:
            continue
        sizes.append(int(idx.size))
        sub = A[np.ix_(idx, idx)]
        if lambda_pave > 0.0:
            sub = (1.0 - lambda_pave) * sub + lambda_pave * np.eye(idx.size, dtype=float)
        paved[np.ix_(idx, idx)] = 0.5 * (sub + sub.T)

    off_norm = float(np.linalg.norm(A - paved, ord="fro"))
    eigs_a = np.linalg.eigvalsh(paved)
    cond_a = float(eigs_a[-1] / eigs_a[0]) if eigs_a[0] > 0.0 else float("inf")

    entry = block_diagonal_r_paving.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=BlockRPavingOut(
            matrix=paved,
            r_blocks=len(sizes),
            off_block_frobenius_norm=off_norm,
            cond_before=cond_b,
            cond_after=cond_a,
            block_sizes=tuple(sizes),
        ),
        flags=(
            Flag(
                FlagCode.SPECTRAL_PAVED,
                {"r_blocks": len(sizes), "off_block_frobenius_norm": off_norm, "cond_after": cond_a},
            ),
        ),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.numerics.psd.block_diagonal_r_paving",
            params={"r_blocks": r_blocks, "lambda_pave": lambda_pave},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/block_r_paving@1",
    )

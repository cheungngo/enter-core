"""Canonical linear-algebra solver hierarchy (Cholesky -> QR -> SVD) with conditioning diagnostics (EC-065; ADR-009)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from enter_core.numerics.policy import DEFAULT_NUMERICAL_POLICY, NumericalPolicy
from enter_core.types.lifted import Lifted, MissingReason


@dataclass(frozen=True, slots=True)
class LinearSolveResult:
    """Result of solving A x = b with explicit rank, conditioning, and backward-error audit."""

    solution: np.ndarray | None
    solver: str
    rank: int
    condition_number: Lifted[float]
    residual_norm: Lifted[float]
    backward_error: Lifted[float]
    regularization: float | None
    status: str


def solve_linear_system(
    A: np.ndarray,
    b: np.ndarray,
    *,
    symmetric_pd: bool = False,
    regularization: float | None = None,
    policy: NumericalPolicy = DEFAULT_NUMERICAL_POLICY,
) -> LinearSolveResult:
    """Solve A x = b using Cholesky (for validated SPD), QR (for full-rank), or SVD (diagnostic/rank-deficient).

    Never silently falls back from an identified full-rank solve to an unidentified minimum-norm
    solution without declaring ``status="RANK_DEFICIENT"`` and ``solver="svd"``.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if A_arr.ndim != 2 or b_arr.ndim not in (1, 2) or A_arr.shape[0] != b_arr.shape[0]:
        miss = Lifted.missing(MissingReason.INVALID_INPUT)
        return LinearSolveResult(None, "none", 0, miss, miss, miss, regularization, "INVALID_INPUT")
    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        miss = Lifted.missing(MissingReason.NON_FINITE)
        return LinearSolveResult(None, "none", 0, miss, miss, miss, regularization, "NON_FINITE")

    m, n = A_arr.shape
    A_work = A_arr.copy()
    if regularization is not None:
        if not math.isfinite(regularization) or regularization < 0.0:
            miss = Lifted.missing(MissingReason.INVALID_INPUT)
            return LinearSolveResult(None, "none", 0, miss, miss, miss, regularization, "INVALID_INPUT")
        if m == n and regularization > 0.0:
            A_work = A_work + regularization * np.eye(n, dtype=np.float64)

    svals = np.linalg.svd(A_work, compute_uv=False)
    tol = policy.rank_tolerance if policy.rank_tolerance is not None else float(max(m, n) * np.finfo(np.float64).eps * (svals[0] if svals.size else 1.0))
    rank = int(np.sum(svals > tol))
    cond = Lifted.of(float(svals[0] / svals[-1])) if (svals.size > 0 and svals[-1] > 0.0) else Lifted.missing(MissingReason.RANK_DEFICIENT)

    def _audit(x: np.ndarray, solver_name: str, status: str) -> LinearSolveResult:
        res = b_arr - A_work @ x
        rn = float(np.linalg.norm(res))
        denom = float(np.linalg.norm(A_work) * np.linalg.norm(x) + np.linalg.norm(b_arr))
        berr = Lifted.of(rn / denom) if denom > 0.0 else Lifted.of(0.0)
        x_ro = np.array(x, dtype=np.float64, copy=True)
        x_ro.setflags(write=False)
        return LinearSolveResult(
            solution=x_ro,
            solver=solver_name,
            rank=rank,
            condition_number=cond,
            residual_norm=Lifted.of(rn),
            backward_error=berr,
            regularization=regularization,
            status=status,
        )

    if symmetric_pd and m == n and np.allclose(A_work, A_work.T, atol=policy.symmetry_tolerance):
        try:
            cho, lower = linalg.cho_factor(A_work, lower=True, check_finite=False)
            x = linalg.cho_solve((cho, lower), b_arr, check_finite=False)
            status = "REGULARIZED" if (regularization and regularization > 0.0) else "SOLVED"
            return _audit(x, "cholesky", status)
        except linalg.LinAlgError:
            pass

    if rank == min(m, n) and m >= n:
        q, r = np.linalg.qr(A_work, mode="reduced")
        try:
            x = linalg.solve_triangular(r, q.T @ b_arr, check_finite=False)
            status = "REGULARIZED" if (regularization and regularization > 0.0) else "SOLVED"
            return _audit(x, "qr", status)
        except linalg.LinAlgError:
            pass

    # Rank-deficient or underdetermined: explicit SVD solve
    x, *_ = np.linalg.lstsq(A_work, b_arr, rcond=None)
    status = "RANK_DEFICIENT" if rank < min(m, n) else ("UNDERDETERMINED" if m < n else "SOLVED")
    return _audit(x, "svd", status)

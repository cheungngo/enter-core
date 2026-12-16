"""Study-facing statistical wrappers and typed MR primitives (EC-1, EC-2, EC-11).

Provides thin array-level wrappers for Benjamini-Hochberg FDR and ACAT with explicit
upper clamp and reason-preserving missingness, plus typed Mendelian Randomization
primitives (Wald ratio, fixed-effect IVW, multiplicative random-effects IVW, and
sample-size Steiger R^2 directionality test distinct from steiger_dependent_r_test).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import stats

from enter_core._version import __version__
from enter_core.contracts.semantic_registry import (
    ExecutionStage,
    ExecutionWitness,
    ParameterKind,
    UncertaintyOrigin,
    validate_mr_parameter_eligibility,
)
from enter_core.types.lifted import Lifted, MissingReason


@dataclass(frozen=True)
class ArrayBHResult:
    """Array-level BH FDR result preserving dropped-entry reasons and execution witness."""

    q_values: tuple[Lifted[float], ...]
    n_valid: int
    n_dropped: int
    dropped_indices: tuple[int, ...]
    witness: ExecutionWitness


@dataclass(frozen=True)
class ArrayACATResult:
    """Array-level ACAT result with explicit upper clamp and execution witness."""

    p_value: Lifted[float]
    p_max_clamp: float
    n_valid: int
    n_dropped: int
    dropped_indices: tuple[int, ...]
    witness: ExecutionWitness


@dataclass(frozen=True)
class MRResult:
    """Typed Mendelian Randomization result (Wald or IVW)."""

    method_id: str
    beta: Lifted[float]
    se: Lifted[float]
    p_value: Lifted[float]
    n_instruments: int
    mean_f: Lifted[float]
    cochran_q: Lifted[float]
    cochran_q_p: Lifted[float]
    i2: Lifted[float]
    egger_intercept: Lifted[float]
    egger_p: Lifted[float]
    parameter_kind: ParameterKind
    uncertainty_origin: UncertaintyOrigin
    witness: ExecutionWitness


@dataclass(frozen=True)
class SteigerDirectionalityResult:
    """Sample-size Steiger R^2 directionality diagnostic (distinct from steiger_dependent_r_test)."""

    method_id: str
    r2_exposure: Lifted[float]
    r2_outcome: Lifted[float]
    correct_causal_direction: bool | None
    steiger_z: Lifted[float]
    steiger_p: Lifted[float]
    n_exposure: int
    n_outcome: int
    witness: ExecutionWitness


def _make_witness(operation_id: str, implementation: str, payload: Any) -> ExecutionWitness:
    return ExecutionWitness.create(
        operation_id=operation_id,
        requested_backend="enter-core",
        implementation=implementation,
        version=__version__,
        stage=ExecutionStage.EXECUTED,
        fallback_used=False,
        input_payload=payload,
    )


def bh_fdr_array(p_values: Sequence[float]) -> ArrayBHResult:
    """Benjamini-Hochberg FDR adjustment on plain float sequences with NaN preservation (EC-1)."""
    arr = [float(x) if x is not None else math.nan for x in p_values]
    valid_idx: list[int] = []
    valid_p: list[float] = []
    dropped: list[int] = []
    for i, val in enumerate(arr):
        if math.isfinite(val) and 0.0 <= val <= 1.0:
            valid_idx.append(i)
            valid_p.append(val)
        else:
            dropped.append(i)

    out: list[Lifted[float]] = [Lifted.missing(MissingReason.INVALID_INPUT) for _ in arr]
    m = len(valid_p)
    if m > 0:
        order = np.argsort(valid_p, kind="mergesort")
        q_sorted = np.empty(m, dtype=np.float64)
        running_min = 1.0
        for rank_rev in range(m - 1, -1, -1):
            rank = rank_rev + 1
            p_val = valid_p[int(order[rank_rev])]
            q_val = min(running_min, p_val * m / rank)
            running_min = min(1.0, max(0.0, q_val))
            q_sorted[rank_rev] = running_min
        for pos, orig_idx_pos in enumerate(order):
            out[valid_idx[int(orig_idx_pos)]] = Lifted.of(float(q_sorted[pos]))

    witness = _make_witness("multiplicity.bh.v1", "enter_core.study_stats.bh_fdr_array", arr)
    return ArrayBHResult(
        q_values=tuple(out),
        n_valid=m,
        n_dropped=len(dropped),
        dropped_indices=tuple(dropped),
        witness=witness,
    )


def acat_array(
    p_values: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    p_max: float = 0.999,
    p_min: float = 1e-300,
) -> ArrayACATResult:
    """Cauchy combination test (ACAT) on plain float sequences with explicit upper clamp (EC-1)."""
    if not (0.5 < p_max < 1.0):
        raise ValueError(f"p_max clamp must be in (0.5, 1.0), got {p_max}")
    arr = [float(x) if x is not None else math.nan for x in p_values]
    w_arr = [1.0] * len(arr) if weights is None else [float(w) for w in weights]
    if len(w_arr) != len(arr):
        raise ValueError("weights length must match p_values length")

    valid_p: list[float] = []
    valid_w: list[float] = []
    dropped: list[int] = []
    for i, (pv, wv) in enumerate(zip(arr, w_arr)):
        if math.isfinite(pv) and 0.0 <= pv <= 1.0 and math.isfinite(wv) and wv > 0.0:
            valid_p.append(min(max(pv, p_min), p_max))
            valid_w.append(wv)
        else:
            dropped.append(i)

    witness = _make_witness(
        "combine.acat.logspace.v1",
        "enter_core.study_stats.acat_array",
        {"p_values": arr, "p_max": p_max},
    )
    if not valid_p:
        return ArrayACATResult(
            p_value=Lifted.missing(MissingReason.INVALID_INPUT),
            p_max_clamp=p_max,
            n_valid=0,
            n_dropped=len(dropped),
            dropped_indices=tuple(dropped),
            witness=witness,
        )

    w_sum = sum(valid_w)
    norm_w = [w / w_sum for w in valid_w]
    t_stat = 0.0
    for pv, nw in zip(valid_p, norm_w):
        if pv < 1e-15:
            t_stat += nw / (pv * math.pi)
        else:
            t_stat += nw * math.tan((0.5 - pv) * math.pi)

    if t_stat > 1e15:
        p_comb = 1.0 / (t_stat * math.pi)
    else:
        p_comb = 0.5 - math.atan(t_stat) / math.pi
    p_comb = min(max(p_comb, 0.0), 1.0)
    return ArrayACATResult(
        p_value=Lifted.of(float(p_comb)),
        p_max_clamp=p_max,
        n_valid=len(valid_p),
        n_dropped=len(dropped),
        dropped_indices=tuple(dropped),
        witness=witness,
    )


def mr_wald_ratio(
    beta_exp: float,
    se_exp: float,
    beta_out: float,
    se_out: float,
    *,
    parameter_kind: ParameterKind = ParameterKind.MARGINAL_EFFECT,
    uncertainty_origin: UncertaintyOrigin = UncertaintyOrigin.REPORTED,
) -> MRResult:
    """First-order single-instrument Wald ratio MR estimator (EC-2, mr.wald.first_order.v1)."""
    validate_mr_parameter_eligibility(parameter_kind, uncertainty_origin)
    witness = _make_witness(
        "mr.wald.first_order.v1",
        "enter_core.study_stats.mr_wald_ratio",
        [beta_exp, se_exp, beta_out, se_out],
    )
    vals = (beta_exp, se_exp, beta_out, se_out)
    if any(v is None or not math.isfinite(float(v)) for v in vals) or se_exp <= 0.0 or se_out <= 0.0 or beta_exp == 0.0:
        return MRResult(
            method_id="mr.wald.first_order.v1",
            beta=Lifted.missing(MissingReason.MISSING_INSTRUMENT),
            se=Lifted.missing(MissingReason.MISSING_INSTRUMENT),
            p_value=Lifted.missing(MissingReason.MISSING_INSTRUMENT),
            n_instruments=0,
            mean_f=Lifted.missing(MissingReason.MISSING_INSTRUMENT),
            cochran_q=Lifted.missing(MissingReason.NOT_EVALUATED),
            cochran_q_p=Lifted.missing(MissingReason.NOT_EVALUATED),
            i2=Lifted.missing(MissingReason.NOT_EVALUATED),
            egger_intercept=Lifted.missing(MissingReason.NOT_EVALUATED),
            egger_p=Lifted.missing(MissingReason.NOT_EVALUATED),
            parameter_kind=parameter_kind,
            uncertainty_origin=uncertainty_origin,
            witness=witness,
        )

    b_iv = float(beta_out) / float(beta_exp)
    se_iv = float(se_out) / abs(float(beta_exp))
    z_iv = b_iv / se_iv
    p_iv = float(2.0 * stats.norm.sf(abs(z_iv)))
    f_stat = (float(beta_exp) / float(se_exp)) ** 2
    return MRResult(
        method_id="mr.wald.first_order.v1",
        beta=Lifted.of(b_iv),
        se=Lifted.of(se_iv),
        p_value=Lifted.of(p_iv),
        n_instruments=1,
        mean_f=Lifted.of(f_stat),
        cochran_q=Lifted.missing(MissingReason.NOT_EVALUATED),
        cochran_q_p=Lifted.missing(MissingReason.NOT_EVALUATED),
        i2=Lifted.missing(MissingReason.NOT_EVALUATED),
        egger_intercept=Lifted.missing(MissingReason.NOT_EVALUATED),
        egger_p=Lifted.missing(MissingReason.NOT_EVALUATED),
        parameter_kind=parameter_kind,
        uncertainty_origin=uncertainty_origin,
        witness=witness,
    )


def mr_ivw(
    beta_exp: Sequence[float],
    se_exp: Sequence[float],
    beta_out: Sequence[float],
    se_out: Sequence[float],
    *,
    model: str = "mre",
    parameter_kind: ParameterKind = ParameterKind.MARGINAL_EFFECT,
    uncertainty_origin: UncertaintyOrigin = UncertaintyOrigin.REPORTED,
) -> MRResult:
    """Fixed-effect or multiplicative random-effects IVW MR with Cochran Q, I^2, Egger (EC-2)."""
    validate_mr_parameter_eligibility(parameter_kind, uncertainty_origin)
    if model not in ("fixed", "mre"):
        raise ValueError(f"model must be 'fixed' or 'mre', got {model!r}")
    method_id = "mr.ivw.fixed.v1" if model == "fixed" else "mr.ivw.mre.v1"

    bx = np.asarray(beta_exp, dtype=np.float64)
    sx = np.asarray(se_exp, dtype=np.float64)
    by = np.asarray(beta_out, dtype=np.float64)
    sy = np.asarray(se_out, dtype=np.float64)
    if not (bx.shape == sx.shape == by.shape == sy.shape):
        raise ValueError("All MR input arrays must have identical shape")

    mask = np.isfinite(bx) & np.isfinite(sx) & np.isfinite(by) & np.isfinite(sy) & (sx > 0) & (sy > 0) & (bx != 0)
    bx, sx, by, sy = bx[mask], sx[mask], by[mask], sy[mask]
    k = int(bx.size)
    witness = _make_witness(method_id, "enter_core.study_stats.mr_ivw", {"k": k, "model": model})

    if k == 0:
        miss = Lifted.missing(MissingReason.MISSING_INSTRUMENT)
        return MRResult(
            method_id=method_id,
            beta=miss,
            se=miss,
            p_value=miss,
            n_instruments=0,
            mean_f=miss,
            cochran_q=Lifted.missing(MissingReason.NOT_EVALUATED),
            cochran_q_p=Lifted.missing(MissingReason.NOT_EVALUATED),
            i2=Lifted.missing(MissingReason.NOT_EVALUATED),
            egger_intercept=Lifted.missing(MissingReason.NOT_EVALUATED),
            egger_p=Lifted.missing(MissingReason.NOT_EVALUATED),
            parameter_kind=parameter_kind,
            uncertainty_origin=uncertainty_origin,
            witness=witness,
        )
    if k == 1:
        res = mr_wald_ratio(
            float(bx[0]),
            float(sx[0]),
            float(by[0]),
            float(sy[0]),
            parameter_kind=parameter_kind,
            uncertainty_origin=uncertainty_origin,
        )
        return res

    w = 1.0 / (sy ** 2)
    denom = float(np.sum(w * (bx ** 2)))
    beta_hat = float(np.sum(w * bx * by) / denom)
    se_fe = math.sqrt(1.0 / denom)
    q_stat = float(np.sum(w * ((by - beta_hat * bx) ** 2)))
    df = k - 1
    q_p = float(stats.chi2.sf(q_stat, df))
    i2_val = max(0.0, (q_stat - df) / q_stat) if q_stat > 0.0 else 0.0
    phi = max(1.0, q_stat / df) if model == "mre" else 1.0
    se_final = se_fe * math.sqrt(phi)
    p_final = float(2.0 * stats.norm.sf(abs(beta_hat / se_final)))
    mean_f = float(np.mean((bx / sx) ** 2))

    egger_int: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    egger_p: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    if k >= 3:
        # Orient exposure effects positive for Egger regression
        sign = np.where(bx < 0, -1.0, 1.0)
        bx_pos = bx * sign
        by_pos = by * sign
        X = np.column_stack([np.ones(k), bx_pos])
        W_mat = np.diag(w)
        xtwx = X.T @ W_mat @ X
        if np.linalg.cond(xtwx) < 1e12:
            cov_b = np.linalg.inv(xtwx)
            coef = cov_b @ (X.T @ W_mat @ by_pos)
            resid = by_pos - X @ coef
            sigma2 = max(1.0, float(np.sum(w * resid ** 2)) / (k - 2))
            se_int = math.sqrt(float(cov_b[0, 0]) * sigma2)
            t_int = float(coef[0]) / se_int if se_int > 0 else 0.0
            egger_int = Lifted.of(float(coef[0]))
            egger_p = Lifted.of(float(2.0 * stats.t.sf(abs(t_int), df=k - 2)))

    return MRResult(
        method_id=method_id,
        beta=Lifted.of(beta_hat),
        se=Lifted.of(se_final),
        p_value=Lifted.of(p_final),
        n_instruments=k,
        mean_f=Lifted.of(mean_f),
        cochran_q=Lifted.of(q_stat),
        cochran_q_p=Lifted.of(q_p),
        i2=Lifted.of(i2_val),
        egger_intercept=egger_int,
        egger_p=egger_p,
        parameter_kind=parameter_kind,
        uncertainty_origin=uncertainty_origin,
        witness=witness,
    )


def steiger_directionality_test(
    r2_exposure: float,
    r2_outcome: float,
    n_exposure: int,
    n_outcome: int,
) -> SteigerDirectionalityResult:
    """Sample-size Steiger R^2 directionality test (mr.steiger.directionality.v1).

    Distinct from `enter_core.meta.steiger_dependent_r_test` (Steiger 1980 dependent
    correlation comparison). Uses Fisher z-transformation of sqrt(R^2) with independent
    sample sizes n_exposure and n_outcome.
    """
    witness = _make_witness(
        "mr.steiger.directionality.v1",
        "enter_core.study_stats.steiger_directionality_test",
        {"r2_exposure": r2_exposure, "r2_outcome": r2_outcome, "n_exp": n_exposure, "n_out": n_outcome},
    )
    if (
        not math.isfinite(r2_exposure)
        or not math.isfinite(r2_outcome)
        or not (0.0 < r2_exposure < 1.0)
        or not (0.0 <= r2_outcome < 1.0)
        or n_exposure <= 3
        or n_outcome <= 3
    ):
        miss_f = Lifted.missing(MissingReason.INVALID_INPUT)
        return SteigerDirectionalityResult(
            method_id="mr.steiger.directionality.v1",
            r2_exposure=miss_f,
            r2_outcome=miss_f,
            correct_causal_direction=None,
            steiger_z=miss_f,
            steiger_p=miss_f,
            n_exposure=n_exposure,
            n_outcome=n_outcome,
            witness=witness,
        )

    r_exp = math.sqrt(r2_exposure)
    r_out = math.sqrt(r2_outcome)
    z_exp = math.atanh(min(r_exp, 1.0 - 1e-12))
    z_out = math.atanh(min(r_out, 1.0 - 1e-12))
    se_diff = math.sqrt(1.0 / (n_exposure - 3) + 1.0 / (n_outcome - 3))
    z_stat = (z_exp - z_out) / se_diff
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return SteigerDirectionalityResult(
        method_id="mr.steiger.directionality.v1",
        r2_exposure=Lifted.of(float(r2_exposure)),
        r2_outcome=Lifted.of(float(r2_outcome)),
        correct_causal_direction=bool(r2_exposure > r2_outcome),
        steiger_z=Lifted.of(float(z_stat)),
        steiger_p=Lifted.of(p_val),
        n_exposure=int(n_exposure),
        n_outcome=int(n_outcome),
        witness=witness,
    )

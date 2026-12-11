"""MAGMA-style probit gene-set scoring and GLS competitive enrichment (shared with Enter-TWAS)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import norm

from enter_core.claims.decorators import claim
from enter_core.numerics.psd import nearest_correlation_higham
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class GenesetGLSOut:
    beta: float
    se: float
    z_score: float
    pvalue: PValue
    n_genes: int
    n_in_set: int
    condition_number: float


def magma_probit_score(pvalues: Sequence[float] | np.ndarray, *, min_p: float = 1e-300) -> np.ndarray:
    """Convert gene-level p-values to upper-tail normal probit scores Phi^{-1}(1 - p)."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("pvalues must be a non-empty finite 1D sequence.")
    p_clipped = np.clip(p, min_p, 1.0 - 1e-15)
    return np.asarray(norm.isf(p_clipped), dtype=float)


@claim("COMBINE.GENESET_GLS")
def gls_competitive_z(
    gene_probit_scores: Sequence[float] | np.ndarray,
    in_set_indicator: Sequence[bool | int | float] | np.ndarray,
    gene_corr: np.ndarray | None = None,
    *,
    covariates: np.ndarray | None = None,
    ridge: float = 1e-4,
) -> Result[GenesetGLSOut]:
    """MAGMA-style competitive GLS enrichment test accounting for gene-gene LD correlation.

    Fits y = X beta + eps, Cov(eps) = R_reg, where column 1 of X is the binary set indicator
    (column 0 is intercept, followed by optional covariates), returning the one-sided upper-tail
    competitive enrichment Z-statistic and log-space PValue.
    """
    y = np.asarray(gene_probit_scores, dtype=float)
    s = np.asarray(in_set_indicator, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size or y.size < 3:
        raise ValueError("gene_probit_scores and in_set_indicator must be 1D with equal length >= 3.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(s))):
        raise ValueError("Inputs must be finite.")
    n = y.size
    n_in = int(np.sum(s > 0.5))
    if n_in == 0 or n_in == n:
        raise ValueError("in_set_indicator must contain both in-set and out-of-set genes.")

    cols = [np.ones(n, dtype=float), s]
    if covariates is not None:
        cov = np.asarray(covariates, dtype=float)
        if cov.ndim == 1:
            cov = cov[:, None]
        if cov.shape[0] != n or not np.all(np.isfinite(cov)):
            raise ValueError("covariates must be finite with rows matching gene count.")
        cols.append(cov)
    X = np.column_stack(cols)

    flags: list[Flag] = []
    if gene_corr is None:
        R = np.eye(n, dtype=float)
        flags.append(Flag(FlagCode.UNBOUNDED_SIGMA, {"reason": "no_gene_corr_assumed_identity"}))
    else:
        R_raw = np.asarray(gene_corr, dtype=float)
        if R_raw.shape != (n, n):
            raise ValueError(f"gene_corr shape {R_raw.shape} does not match n={n}.")
        psd_res = nearest_correlation_higham(R_raw)
        R = psd_res.value.matrix
        flags.extend(psd_res.flags)

    R_reg = (1.0 - ridge) * R + ridge * np.eye(n, dtype=float)
    R_reg = 0.5 * (R_reg + R_reg.T)
    eigs = np.linalg.eigvalsh(R_reg)
    cond = float(eigs[-1] / eigs[0]) if eigs[0] > 0.0 else float("inf")
    if cond > 1e6:
        flags.append(Flag(FlagCode.ILL_CONDITIONED_V, {"condition_number": cond}))

    R_inv_X = np.linalg.solve(R_reg, X)
    R_inv_y = np.linalg.solve(R_reg, y)
    XtRinvX = X.T @ R_inv_X
    XtRinvy = X.T @ R_inv_y
    beta_hat = np.linalg.solve(XtRinvX, XtRinvy)

    resid = y - X @ beta_hat
    dof = max(1, n - X.shape[1])
    sigma2 = float(resid @ np.linalg.solve(R_reg, resid)) / dof
    cov_beta = sigma2 * np.linalg.inv(XtRinvX)
    se_set = math.sqrt(max(float(cov_beta[1, 1]), 1e-18))
    b_set = float(beta_hat[1])
    z_val = b_set / se_set
    pv = PValue.from_z(z_val, two_sided=False, tail=Tail.UPPER)

    entry = gls_competitive_z.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=GenesetGLSOut(
            beta=b_set,
            se=se_set,
            z_score=z_val,
            pvalue=pv,
            n_genes=n,
            n_in_set=n_in,
            condition_number=cond,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.combine.genesets.gls_competitive_z",
            params={"n_genes": n, "n_in_set": n_in, "ridge": ridge},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/geneset_gls@1",
    )

"""CR2 bias-reduced linearization cluster-robust SEs with Bell-McCaffrey / Satterthwaite df."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import t as student_t

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Flag, FlagCode, Provenance, Result


@dataclass(frozen=True, slots=True)
class CR2Out:
    coef: np.ndarray
    vcov_cr2: np.ndarray
    se: np.ndarray
    df_satterthwaite: np.ndarray
    t_stats: np.ndarray
    pvalues: tuple[PValue, ...]
    n_clusters: int
    cluster_level: str
    min_eig_ih: float


def _sym_inv_sqrt(mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric inverse square root M^{-1/2} without silently flooring small eigenvalues."""
    M = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(M)
    lam_min = float(vals[0])
    if lam_min <= 1e-12:
        # Moore-Penrose pseudoinverse sqrt for singular blocks (caller flags CR2_ILL_CONDITIONED)
        inv_s = np.where(vals > 1e-12, 1.0 / np.sqrt(np.maximum(vals, 1e-12)), 0.0)
    else:
        inv_s = 1.0 / np.sqrt(vals)
    return (vecs * inv_s) @ vecs.T, lam_min


@claim("SPATIAL.CLUSTER_CR2")
def cr2_cluster_se(
    X: np.ndarray,
    y: np.ndarray,
    *,
    donor_clusters: Sequence[Any],
    weights: np.ndarray | None = None,
    cluster_level: str = "donor",
) -> Result[CR2Out]:
    """Compute CR2 cluster-robust SEs and Bell-McCaffrey / Satterthwaite df (Pustejovsky & Tipton 2018).

    Consistent W^{1/2} transformation: X_tilde = W^{1/2} X, y_tilde = W^{1/2} y.
    Flags CR2_ILL_CONDITIONED when min eig(I - H_gg) < 0.1 without flooring.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, p = X_arr.shape
    if len(donor_clusters) != n:
        raise ValueError("donor_clusters length must match X rows.")
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0.0):
        raise ValueError("weights must be non-negative with length n.")

    sw = np.sqrt(w)
    Xt = X_arr * sw[:, None]
    yt = y_arr * sw
    XtX = Xt.T @ Xt
    bread = np.linalg.inv(XtX)
    coef = bread @ (Xt.T @ yt)
    et = yt - Xt @ coef

    clust_arr = np.asarray(donor_clusters, dtype=object)
    unique_c = list(dict.fromkeys(clust_arr.tolist()))
    G = len(unique_c)
    if G < 2:
        raise ValueError("At least 2 clusters are required for CR2 inference.")

    meat = np.zeros((p, p), dtype=float)
    min_eig_all = float("inf")
    g_mats: list[np.ndarray] = []

    for c in unique_c:
        idx = np.where(clust_arr == c)[0]
        Xg = Xt[idx]
        eg = et[idx]
        Hg = Xg @ bread @ Xg.T
        I_minus_H = np.eye(len(idx)) - Hg
        A_g, lam_min = _sym_inv_sqrt(I_minus_H)
        min_eig_all = min(min_eig_all, lam_min)
        u_g = Xg.T @ (A_g @ eg)
        meat += np.outer(u_g, u_g)
        # For Satterthwaite df: M_g = (I - H)_{g,.} -> compute G_g matrices for each contrast
        # Exact BM/Satterthwaite working matrix: B_g = (I - H)_{., g} A_g X_g bread
        g_mats.append((idx, A_g, Xg))  # type: ignore[arg-type]

    vcov = bread @ meat @ bread
    vcov = 0.5 * (vcov + vcov.T)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    # Exact Bell-McCaffrey / Satterthwaite df under working-independence (I_n)
    # For each parameter j, l_j = e_j (unit vector), g_j_g = (I - H)_{.,g} A_g X_g bread l_j
    H_full = Xt @ bread @ Xt.T
    I_minus_H_full = np.eye(n) - H_full
    df_satt = np.empty(p, dtype=float)
    for j in range(p):
        ej = np.zeros(p, dtype=float)
        ej[j] = 1.0
        vecs_j: list[np.ndarray] = []
        for idx, A_g, Xg in g_mats:  # type: ignore[misc]
            v = I_minus_H_full[:, idx] @ (A_g @ (Xg @ (bread @ ej)))
            vecs_j.append(v)
        V_j = np.column_stack(vecs_j)  # (n, G)
        M_j = V_j.T @ V_j              # (G, G)
        tr1 = float(np.trace(M_j))
        tr2 = float(np.sum(M_j * M_j))
        df_satt[j] = (tr1 * tr1) / tr2 if tr2 > 1e-18 else float(G - 1)

    t_stats = coef / se
    pvs: list[PValue] = []
    for j in range(p):
        lp = min(0.0, float(student_t.logsf(abs(float(t_stats[j])), df=max(float(df_satt[j]), 1e-6))) + math.log(2.0))
        pvs.append(PValue(lp, tail=Tail.TWO_SIDED))

    flags: list[Flag] = []
    if min_eig_all < 0.1:
        flags.append(Flag(FlagCode.CR2_ILL_CONDITIONED, {"min_eig_I_minus_H": min_eig_all}))

    entry = cr2_cluster_se.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=CR2Out(
            coef=coef,
            vcov_cr2=vcov,
            se=se,
            df_satterthwaite=df_satt,
            t_stats=t_stats,
            pvalues=tuple(pvs),
            n_clusters=G,
            cluster_level=cluster_level,
            min_eig_ih=min_eig_all,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.spatial.cluster_se.cr2_cluster_se",
            params={"n_clusters": G, "cluster_level": cluster_level, "n": n, "p": p},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spatial_regression@1",
    )

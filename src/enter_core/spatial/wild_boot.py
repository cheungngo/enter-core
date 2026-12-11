"""Wild Cluster Restricted (WCR) bootstrap-t with Rademacher or Webb (G < 12) weights."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage

_WEBB_POINTS = np.array(
    [-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)], dtype=float
)
_RADEMACHER_POINTS = np.array([-1.0, 1.0], dtype=float)


@dataclass(frozen=True, slots=True)
class WildBootOut:
    t_observed: float
    pvalue: PValue
    weight_scheme: str
    n_clusters: int
    n_boot: int
    n_possible_distinct_draws: int


def _cr0_se_j(X: np.ndarray, resid: np.ndarray, cluster_indices: list[np.ndarray], j: int) -> float:
    bread = np.linalg.inv(X.T @ X)
    G = len(cluster_indices)
    n, p = X.shape
    meat = np.zeros((p, p), dtype=float)
    for idx in cluster_indices:
        u = X[idx].T @ resid[idx]
        meat += np.outer(u, u)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - p, 1))
    vcov = scale * (bread @ meat @ bread)
    return math.sqrt(max(float(vcov[j, j]), 1e-18))


@claim("SPATIAL.WILD_BOOT")
def wild_cluster_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    *,
    clusters: Sequence[Any],
    param_index: int,
    rng: np.random.Generator,
    n_boot: int = 999,
    weight_scheme: str = "auto",
) -> Result[WildBootOut]:
    """WCR bootstrap-t test for H0: beta[param_index] = 0 with Rademacher or Webb (G < 12) weights."""
    require_rng(rng)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, p = X_arr.shape
    if not (0 <= param_index < p):
        raise ValueError(f"param_index {param_index} out of range for p={p}.")
    clust_arr = np.asarray(clusters, dtype=object)
    unique_c = list(dict.fromkeys(clust_arr.tolist()))
    G = len(unique_c)
    if G < 2:
        raise ValueError("At least 2 clusters are required.")
    c_indices = [np.where(clust_arr == c)[0] for c in unique_c]

    if weight_scheme == "auto":
        scheme = "webb" if G < 12 else "rademacher"
    elif weight_scheme in ("rademacher", "webb"):
        scheme = weight_scheme
    else:
        raise ValueError(f"Unknown weight_scheme {weight_scheme!r}.")

    pts = _WEBB_POINTS if scheme == "webb" else _RADEMACHER_POINTS
    n_distinct = int(len(pts) ** min(G, 30))

    # Unrestricted fit
    beta_u, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
    resid_u = y_arr - X_arr @ beta_u
    se_u = _cr0_se_j(X_arr, resid_u, c_indices, param_index)
    t_obs = float(beta_u[param_index] / se_u)

    # Restricted fit imposing beta[param_index] = 0
    keep = [k for k in range(p) if k != param_index]
    if keep:
        X_r = X_arr[:, keep]
        beta_r, *_ = np.linalg.lstsq(X_r, y_arr, rcond=None)
        yhat_r = X_r @ beta_r
    else:
        yhat_r = np.zeros(n, dtype=float)
    resid_r = y_arr - yhat_r

    lineage = seed_lineage(rng)
    t_boot = np.empty(n_boot, dtype=float)
    XtX_inv_Xt = np.linalg.pinv(X_arr)
    for b in range(n_boot):
        w_g = rng.choice(pts, size=G, replace=True)
        w_obs = np.empty(n, dtype=float)
        for g_i, idx in enumerate(c_indices):
            w_obs[idx] = w_g[g_i]
        y_star = yhat_r + resid_r * w_obs
        beta_star = XtX_inv_Xt @ y_star
        resid_star = y_star - X_arr @ beta_star
        se_star = _cr0_se_j(X_arr, resid_star, c_indices, param_index)
        t_boot[b] = float(beta_star[param_index] / se_star)

    n_ge = int(np.sum(np.abs(t_boot) >= abs(t_obs)))
    p_val = (n_ge + 1.0) / (n_boot + 1.0)

    entry = wild_cluster_bootstrap.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=WildBootOut(
            t_observed=t_obs,
            pvalue=PValue.from_p(p_val, tail=Tail.TWO_SIDED),
            weight_scheme=scheme,
            n_clusters=G,
            n_boot=n_boot,
            n_possible_distinct_draws=n_distinct,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.spatial.wild_boot.wild_cluster_bootstrap",
            params={"weight_scheme": scheme, "n_clusters": G, "n_boot": n_boot, "param_index": param_index},
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spatial_regression@1",
    )

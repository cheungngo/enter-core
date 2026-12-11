"""Per-section Moran's I spatial autocorrelation with residual-aware parametric bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from enter_core.claims.decorators import claim
from enter_core.types.pvalue import PValue, Tail
from enter_core.types.result import Provenance, Result
from enter_core.types.rng import require_rng, seed_lineage


@dataclass(frozen=True, slots=True)
class SectionMoran:
    section_id: str
    moran_i: float
    pvalue: PValue
    n_spots: int


@dataclass(frozen=True, slots=True)
class MoranOut:
    per_section: dict[str, SectionMoran]


def _moran_i_knn(coords: np.ndarray, values: np.ndarray, k_neighbors: int) -> float:
    n = coords.shape[0]
    k = min(k_neighbors, n - 1)
    tree = cKDTree(coords)
    _, nbrs = tree.query(coords, k=k + 1)
    z = values - float(np.mean(values))
    denom = float(np.sum(z * z))
    if denom <= 1e-18:
        return 0.0
    num = 0.0
    s0 = float(n * k)
    for i in range(n):
        num += float(z[i] * np.sum(z[nbrs[i, 1 : k + 1]]))
    return float((n / s0) * (num / denom))


@claim("SPATIAL.MORAN")
def morans_i_per_section(
    coords: np.ndarray,
    residuals: np.ndarray,
    *,
    section_ids: Sequence[Any],
    rng: np.random.Generator,
    X_design: np.ndarray | None = None,
    k_neighbors: int = 6,
    n_boot: int = 199,
) -> Result[MoranOut]:
    """Compute per-section Moran's I with a residual-aware (projected) parametric bootstrap."""
    require_rng(rng)
    pts = np.asarray(coords, dtype=float)
    res = np.asarray(residuals, dtype=float)
    if pts.shape[0] != res.shape[0] or len(section_ids) != pts.shape[0]:
        raise ValueError("coords, residuals, and section_ids must have identical length.")

    lineage = seed_lineage(rng)
    sec_arr = np.asarray(section_ids, dtype=object)
    out: dict[str, SectionMoran] = {}

    for sec in sorted(set(section_ids), key=str):
        idx = np.where(sec_arr == sec)[0]
        if idx.size < 4:
            raise ValueError(f"Section {sec!r} needs at least 4 spots for Moran's I.")
        c_s = pts[idx]
        r_s = res[idx]
        obs_i = _moran_i_knn(c_s, r_s, k_neighbors)

        # Residual-aware projection matrix M = I - H if X_design is provided
        if X_design is not None:
            Xs = np.asarray(X_design, dtype=float)[idx]
            Q, _ = np.linalg.qr(Xs)
            proj = lambda v: v - Q @ (Q.T @ v)
        else:
            proj = lambda v: v - float(np.mean(v))

        sd = float(np.std(r_s, ddof=1)) if r_s.size > 1 else 1.0
        sd = max(sd, 1e-12)
        boot_vals = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            e_sim = proj(rng.normal(0.0, sd, size=idx.size))
            boot_vals[b] = _moran_i_knn(c_s, e_sim, k_neighbors)
        p_emp = (int(np.sum(boot_vals >= obs_i)) + 1.0) / (n_boot + 1.0)
        out[str(sec)] = SectionMoran(
            section_id=str(sec),
            moran_i=obs_i,
            pvalue=PValue.from_p(p_emp, tail=Tail.UPPER),
            n_spots=int(idx.size),
        )

    entry = morans_i_per_section.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=MoranOut(per_section=out),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.spatial.moran.morans_i_per_section",
            params={"k_neighbors": k_neighbors, "n_boot": n_boot, "n_sections": len(out)},
            seed_lineage=lineage,
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spatial_moran@1",
    )

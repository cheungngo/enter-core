"""Ordered per-section clipped Voronoi spatial weights (Shapely >= 2.1).

Incorporates Oai091 (area regularity), Oai101 (simplex isotropy), Oai224 (per-section percolation),
and Enter-Voronoi-Cone-A (indefinite quadratic obstruction guard).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from enter_core.claims.decorators import claim
from enter_core.types.result import Flag, FlagCode, Provenance, Result


def _require_shapely() -> tuple[Any, str]:
    try:
        import shapely  # type: ignore[import-untyped]

        geos_ver = ".".join(str(x) for x in shapely.geos_version)
        return shapely, geos_ver
    except ImportError as exc:
        raise ImportError(
            "Spatial Voronoi requires optional extra `enter-core[spatial]` (shapely>=2.1)."
        ) from exc


@dataclass(frozen=True, slots=True)
class VoronoiWeightsOut:
    weights: np.ndarray
    areas: np.ndarray
    used_mask: np.ndarray
    n_total: int
    n_used: int
    per_section_percolation: dict[str, float]
    simplex_isotropy_ess_ratio: float
    area_cv: float
    geos_version: str


def simplex_isotropy_diagnostic(weights: np.ndarray) -> float:
    """Oai101 simplex isotropy: effective sample size ratio (1 / sum w_i^2) / n_used in (0, 1]."""
    w = weights[weights > 0.0]
    if w.size == 0:
        return 0.0
    w_norm = w / float(np.sum(w))
    ess = 1.0 / float(np.sum(w_norm ** 2))
    return float(ess / w.size)


def _percolation_largest_cluster(coords: np.ndarray, radius: float) -> float:
    """Oai224 largest connected component fraction at nearest-neighbor distance threshold."""
    n = coords.shape[0]
    if n <= 1:
        return 1.0
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=radius)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    counts: dict[int, int] = {}
    for i in range(n):
        r = find(i)
        counts[r] = counts.get(r, 0) + 1  # enter-lint-allow
    return max(counts.values()) / float(n)


@claim("SPATIAL.VORONOI")
def clipped_voronoi_weights(
    coords: np.ndarray,
    *,
    section_ids: Sequence[str],
    boundary_polygons: Mapping[str, Any] | None = None,
    isotropy_floor: float = 0.20,
) -> Result[VoronoiWeightsOut]:
    """Compute ordered, per-section tissue-clipped Voronoi weights (Shapely >= 2.1)."""
    shapely, geos_ver = _require_shapely()
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("coords must be an (N, 2) array with N >= 3.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("coords must be finite.")
    if len(section_ids) != pts.shape[0]:
        raise ValueError("section_ids length must match coords rows.")

    n = pts.shape[0]
    areas = np.zeros(n, dtype=float)
    weights = np.zeros(n, dtype=float)
    used_mask = np.zeros(n, dtype=bool)
    percolation: dict[str, float] = {}
    flags: list[Flag] = []

    sec_arr = np.asarray(section_ids, dtype=object)
    for sec in sorted(set(section_ids)):
        idx = np.where(sec_arr == sec)[0]
        sec_pts = pts[idx]
        if sec_pts.shape[0] < 3:
            raise ValueError(f"Section {sec!r} has fewer than 3 spots ({sec_pts.shape[0]}).")

        # Guard against duplicate coordinates or zero nearest-neighbour distance
        tree = cKDTree(sec_pts)
        dists, _ = tree.query(sec_pts, k=2)
        nn_dists = dists[:, 1]
        if float(np.min(nn_dists)) <= 1e-12:
            raise ValueError(f"Section {sec!r} contains duplicate coordinates or zero nearest-neighbour distance.")

        mp = shapely.MultiPoint(sec_pts)
        if boundary_polygons is not None and sec in boundary_polygons:
            poly = boundary_polygons[sec]
        else:
            poly = shapely.convex_hull(mp).buffer(float(np.median(nn_dists)) * 0.5)

        # Explicitly exclude spots outside polygon
        point_geoms = shapely.points(sec_pts)
        inside = shapely.covers(poly, point_geoms)
        in_idx = idx[inside]
        if in_idx.size < 3:
            raise ValueError(f"Section {sec!r} has fewer than 3 spots inside its boundary polygon.")

        in_pts = pts[in_idx]
        mp_in = shapely.MultiPoint(in_pts)
        vor = shapely.voronoi_polygons(mp_in, extend_to=poly, ordered=True)
        cells = np.asarray(list(vor.geoms), dtype=object)
        clipped = shapely.intersection(cells, poly)
        sec_areas = np.asarray(shapely.area(clipped), dtype=float)
        if np.any(sec_areas <= 0.0):
            flags.append(Flag(FlagCode.INDEFINITE_QUADRATIC_OBSTRUCTION, {"section": str(sec), "min_area": float(np.min(sec_areas))}))
        sec_total = float(np.sum(sec_areas))
        if sec_total <= 0.0:
            raise ValueError(f"Section {sec!r} clipped Voronoi area sum is non-positive.")

        areas[in_idx] = sec_areas
        weights[in_idx] = sec_areas / sec_total
        used_mask[in_idx] = True

        # Per-section percolation at 1.5 * median NN distance (Oai224)
        in_tree = cKDTree(in_pts)
        in_nn, _ = in_tree.query(in_pts, k=2)
        percolation[str(sec)] = _percolation_largest_cluster(in_pts, radius=1.5 * float(np.median(in_nn[:, 1])))

    used_areas = areas[used_mask]
    # Normalize weights across all used spots to sum to 1
    w_sum = float(np.sum(weights[used_mask]))
    if w_sum > 0.0:
        weights[used_mask] = weights[used_mask] / w_sum
    iso = simplex_isotropy_diagnostic(weights)
    if iso < isotropy_floor:
        flags.append(Flag(FlagCode.LOW_SIMPLEX_ISOTROPY, {"ess_ratio": iso, "floor": isotropy_floor}))
    area_cv = float(np.std(used_areas) / np.mean(used_areas)) if used_areas.size > 0 else 0.0

    entry = clipped_voronoi_weights.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=VoronoiWeightsOut(
            weights=weights,
            areas=areas,
            used_mask=used_mask,
            n_total=n,
            n_used=int(np.sum(used_mask)),
            per_section_percolation=percolation,
            simplex_isotropy_ess_ratio=iso,
            area_cv=area_cv,
            geos_version=geos_ver,
        ),
        flags=tuple(flags),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.spatial.voronoi.clipped_voronoi_weights",
            params={"n_sections": len(percolation), "geos_version": geos_ver},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/spatial_voronoi@1",
    )

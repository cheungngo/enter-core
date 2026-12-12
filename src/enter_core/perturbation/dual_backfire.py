"""Dual-backfire guarded perturbation scoring & efficacy-gated Pareto frontier — Layer 2.

Promoted from Study 086SvCp2 v5.0 and 086SvDp2 v3.0 (cgr-v2.grok.me 5-pillar screening).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_core.claims import claim
from enter_core.types import BAR_INCREMENT, Lifted, MissingReason, require_rng


@dataclass(frozen=True)
class DualBackfireRow:
    """Single compound dual-backfire reversal audit result."""

    compound: str
    n_target_genes: int
    efficacy_restore_z: Lifted[float]
    backfire_inflam_z: Lifted[float]
    backfire_ltp_suppress_z: Lifted[float]
    total_backfire_penalty: float
    backfire_flag: bool
    net_guarded_score: Lifted[float]
    perm_p_efficacy: Lifted[float]
    pareto_optimal: bool
    bar_increment: int = BAR_INCREMENT


@claim("PERTURB.EFFICACY_PARETO")
def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[float],
    net_scores: Sequence[float],
    backfire_flags: Sequence[bool],
) -> tuple[bool, ...]:
    """Compute strict efficacy-gated Pareto optimality.

    A candidate is Pareto-optimal iff it is non-dominated on ``(efficacy, -penalty)``
    AND satisfies ``efficacy > 0.0``, ``net_score > 0.0``, and ``not backfire_flag``.
    This prevents negative-efficacy, zero-penalty controls from landing on the frontier.
    """
    n = len(efficacies)
    if not (len(penalties) == n and len(net_scores) == n and len(backfire_flags) == n):
        raise ValueError("All input sequences must have equal length.")
    out: list[bool] = []
    for i in range(n):
        ei, pi, ni, bfi = float(efficacies[i]), float(penalties[i]), float(net_scores[i]), bool(backfire_flags[i])
        if (not math.isfinite(ei)) or (not math.isfinite(pi)) or (not math.isfinite(ni)):
            out.append(False)
            continue
        if bfi or ei <= 0.0 or ni <= 0.0:
            out.append(False)
            continue
        dominated = False
        for j in range(n):
            if j == i:
                continue
            ej, pj = float(efficacies[j]), float(penalties[j])
            if not (math.isfinite(ej) and math.isfinite(pj)):
                continue
            if (ej >= ei and pj <= pi) and (ej > ei or pj < pi):
                dominated = True
                break
        out.append(not dominated)
    return tuple(out)


@claim("PERTURB.DUAL_BACKFIRE")
def score_dual_backfire_reversal(
    perturb_panel: Mapping[str, Mapping[str, float]],
    target_up_genes: Sequence[str],
    inflam_backfire_genes: Sequence[str],
    ltp_guard_genes: Sequence[str],
    *,
    penalty_weight: float = 1.5,
    backfire_z_threshold: float = 1.0,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> list[DualBackfireRow]:
    """Score perturbation reversal with dual hazard guards, sign-flip perm-p, and gated Pareto."""
    gen = require_rng(rng)
    raw_rows: list[dict[str, object]] = []
    for comp, zmap in perturb_panel.items():
        up_vals = [float(zmap[g]) for g in target_up_genes if g in zmap and math.isfinite(float(zmap[g]))]
        inf_vals = [float(zmap[g]) for g in inflam_backfire_genes if g in zmap and math.isfinite(float(zmap[g]))]
        ltp_vals = [float(zmap[g]) for g in ltp_guard_genes if g in zmap and math.isfinite(float(zmap[g]))]
        if len(up_vals) < 3:
            continue

        eff_z = float(np.sum(up_vals) / math.sqrt(len(up_vals)))
        inf_lifted = (
            Lifted.of(round(float(np.sum(inf_vals) / math.sqrt(len(inf_vals))), 4))
            if inf_vals
            else Lifted.missing(MissingReason.NOT_EVALUATED)
        )
        ltp_lifted = (
            Lifted.of(round(float(-np.sum(ltp_vals) / math.sqrt(len(ltp_vals))), 4))
            if ltp_vals
            else Lifted.missing(MissingReason.NOT_EVALUATED)
        )

        pen_inf = max(0.0, inf_lifted.unwrap()) if inf_lifted.is_missing is False else 0.0
        pen_ltp = max(0.0, ltp_lifted.unwrap()) if ltp_lifted.is_missing is False else 0.0
        total_bf = round(pen_inf + pen_ltp, 4)
        bf_flag = bool(
            (inf_lifted.is_missing is False and inf_lifted.unwrap() > backfire_z_threshold)
            or (ltp_lifted.is_missing is False and ltp_lifted.unwrap() > backfire_z_threshold)
        )
        net_score = round(eff_z - penalty_weight * total_bf, 4)

        if n_perm >= 50:
            signs = gen.choice(np.array([-1.0, 1.0]), size=(n_perm, len(up_vals)))
            u_arr = np.asarray(up_vals, dtype=np.float64)
            null_z = np.sum(signs * u_arr[None, :], axis=1) / math.sqrt(len(up_vals))
            perm_p = Lifted.of(round(float((1 + int(np.sum(null_z >= eff_z))) / (n_perm + 1)), 5))
        else:
            perm_p = Lifted.missing(MissingReason.NOT_EVALUATED)

        raw_rows.append(
            {
                "compound": str(comp),
                "n_target_genes": len(up_vals),
                "eff_z": round(eff_z, 4),
                "inf_lifted": inf_lifted,
                "ltp_lifted": ltp_lifted,
                "total_bf": total_bf,
                "bf_flag": bf_flag,
                "net_score": net_score,
                "perm_p": perm_p,
            }
        )

    if not raw_rows:
        return []

    pareto_flags = efficacy_gated_pareto_frontier(
        [float(r["eff_z"]) for r in raw_rows],
        [float(r["total_bf"]) for r in raw_rows],
        [float(r["net_score"]) for r in raw_rows],
        [bool(r["bf_flag"]) for r in raw_rows],
    )

    out = [
        DualBackfireRow(
            compound=str(r["compound"]),
            n_target_genes=int(r["n_target_genes"]),
            efficacy_restore_z=Lifted.of(float(r["eff_z"])),
            backfire_inflam_z=r["inf_lifted"],  # type: ignore[arg-type]
            backfire_ltp_suppress_z=r["ltp_lifted"],  # type: ignore[arg-type]
            total_backfire_penalty=float(r["total_bf"]),
            backfire_flag=bool(r["bf_flag"]),
            net_guarded_score=Lifted.of(float(r["net_score"])),
            perm_p_efficacy=r["perm_p"],  # type: ignore[arg-type]
            pareto_optimal=bool(pf),
            bar_increment=BAR_INCREMENT,
        )
        for r, pf in zip(raw_rows, pareto_flags)
    ]
    out.sort(key=lambda row: row.net_guarded_score.unwrap() if row.net_guarded_score.is_missing is False else -math.inf, reverse=True)
    return out

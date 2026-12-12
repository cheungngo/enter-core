"""Dual-backfire guarded perturbation scoring & efficacy-gated Pareto frontier — Layer 2.

Promoted from Study 086SvCp2 v5.0 and 086SvDp2 v3.0 (package provenance only).
v0.5.0: Fail-closed missing backfire panels (no 0.0 coercion; MISS != 0.0) and
strict pre-filtering of disqualified compounds before Pareto dominance checks.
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
    total_backfire_penalty: float | None
    backfire_flag: bool
    net_guarded_score: Lifted[float]
    perm_p_efficacy: Lifted[float]
    pareto_optimal: bool
    backfire_screen_complete: bool = True
    total_backfire_penalty_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_EVALUATED)
    bar_increment: int = BAR_INCREMENT


@claim("PERTURB.EFFICACY_PARETO")
def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[float | None],
    net_scores: Sequence[float | None],
    backfire_flags: Sequence[bool],
) -> tuple[bool, ...]:
    """Compute strict efficacy-gated Pareto optimality.

    A candidate is eligible iff ``efficacy > 0.0``, ``net_score > 0.0``,
    ``penalty`` is finite (not ``None``), and ``not backfire_flag``. Dominance
    is evaluated strictly among eligible candidates so disqualified or toxic
    compounds can never knock a safe candidate off the Pareto frontier.
    """
    n = len(efficacies)
    if not (len(penalties) == n and len(net_scores) == n and len(backfire_flags) == n):
        raise ValueError("All input sequences must have equal length.")

    eligible_idx: list[int] = []
    parsed: list[tuple[float, float, float, bool]] = []
    for i in range(n):
        pi_raw, ni_raw = penalties[i], net_scores[i]
        if pi_raw is None or ni_raw is None:
            parsed.append((math.nan, math.nan, math.nan, True))
            continue
        ei, pi, ni, bfi = float(efficacies[i]), float(pi_raw), float(ni_raw), bool(backfire_flags[i])
        parsed.append((ei, pi, ni, bfi))
        if math.isfinite(ei) and math.isfinite(pi) and math.isfinite(ni) and (not bfi) and ei > 0.0 and ni > 0.0:
            eligible_idx.append(i)

    out = [False] * n
    for i in eligible_idx:
        ei, pi, _, _ = parsed[i]
        dominated = False
        for j in eligible_idx:
            if j == i:
                continue
            ej, pj, _, _ = parsed[j]
            if (ej >= ei and pj <= pi) and (ej > ei or pj < pi):
                dominated = True
                break
        out[i] = not dominated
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
    """Score perturbation reversal with dual hazard guards, sign-flip perm-p, and gated Pareto.

    When either backfire panel is unmeasured, ``total_backfire_penalty`` is ``None``,
    ``total_backfire_penalty_lifted`` and ``net_guarded_score`` are ``Lifted.missing``,
    ``backfire_screen_complete`` is ``False``, and ``pareto_optimal`` is ``False``
    so unscreened compounds can never dominate screened candidates (MISS != 0.0).
    """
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

        screen_complete = (inf_lifted.is_missing is False) and (ltp_lifted.is_missing is False)
        bf_flag = bool(
            (inf_lifted.is_missing is False and inf_lifted.unwrap() > backfire_z_threshold)
            or (ltp_lifted.is_missing is False and ltp_lifted.unwrap() > backfire_z_threshold)
        )

        if screen_complete:
            pen_inf = max(0.0, inf_lifted.unwrap())
            pen_ltp = max(0.0, ltp_lifted.unwrap())
            total_bf: float | None = round(pen_inf + pen_ltp, 4)
            total_bf_lifted = Lifted.of(total_bf)
            net_val = round(eff_z - penalty_weight * total_bf, 4)
            net_lifted = Lifted.of(net_val)
            net_for_pareto: float | None = net_val
        else:
            total_bf = None
            total_bf_lifted = Lifted.missing(MissingReason.NOT_EVALUATED)
            net_lifted = Lifted.missing(MissingReason.NOT_EVALUATED)
            net_for_pareto = None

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
                "total_bf_lifted": total_bf_lifted,
                "bf_flag": bf_flag,
                "screen_complete": screen_complete,
                "net_lifted": net_lifted,
                "net_for_pareto": net_for_pareto,
                "perm_p": perm_p,
            }
        )

    if not raw_rows:
        return []

    pareto_flags = efficacy_gated_pareto_frontier(
        [float(r["eff_z"]) for r in raw_rows],
        [r["total_bf"] for r in raw_rows],  # type: ignore[arg-type]
        [r["net_for_pareto"] for r in raw_rows],  # type: ignore[arg-type]
        [bool(r["bf_flag"]) or (not bool(r["screen_complete"])) for r in raw_rows],
    )

    out = [
        DualBackfireRow(
            compound=str(r["compound"]),
            n_target_genes=int(r["n_target_genes"]),
            efficacy_restore_z=Lifted.of(float(r["eff_z"])),
            backfire_inflam_z=r["inf_lifted"],  # type: ignore[arg-type]
            backfire_ltp_suppress_z=r["ltp_lifted"],  # type: ignore[arg-type]
            total_backfire_penalty=r["total_bf"],  # type: ignore[arg-type]
            backfire_flag=bool(r["bf_flag"]),
            net_guarded_score=r["net_lifted"],  # type: ignore[arg-type]
            perm_p_efficacy=r["perm_p"],  # type: ignore[arg-type]
            pareto_optimal=bool(pf),
            backfire_screen_complete=bool(r["screen_complete"]),
            total_backfire_penalty_lifted=r["total_bf_lifted"],  # type: ignore[arg-type]
            bar_increment=BAR_INCREMENT,
        )
        for r, pf in zip(raw_rows, pareto_flags)
    ]
    out.sort(
        key=lambda row: row.net_guarded_score.unwrap() if row.net_guarded_score.is_missing is False else -math.inf,
        reverse=True,
    )
    return out

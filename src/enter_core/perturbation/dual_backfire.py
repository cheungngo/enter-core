"""Dual-signature guarded perturbation scoring & eligible signature Pareto frontier — Layer 2.

Implements Section 50 (computational signature terminology & explicit non-transfer metadata)
and EC-028 (full float64 precision without internal rounding). Preserves legacy function
and field names as compatibility aliases.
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
    """Single compound computational signature reversal audit result.

    Computational signature agreement does NOT establish clinical efficacy or safety
    (``analysis_scope == 'COMPUTATIONAL_SIGNATURE'``, ``bar_increment == 0``).
    """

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
    analysis_scope: str = "COMPUTATIONAL_SIGNATURE"
    clinical_efficacy_established: bool = False
    clinical_safety_established: bool = False
    causal_mechanism_established: bool = False

    @property
    def signature_reversal_score(self) -> Lifted[float]:
        return self.efficacy_restore_z

    @property
    def composite_signature_score(self) -> Lifted[float]:
        return self.net_guarded_score

    @property
    def discordant_signature_flag(self) -> bool:
        return self.backfire_flag

    @property
    def passes_declared_computational_guard(self) -> bool:
        return self.backfire_screen_complete and (not self.backfire_flag)


SignatureReversalRow = DualBackfireRow


@claim("PERTURB.EFFICACY_PARETO")
def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[float | None],
    net_scores: Sequence[float | None],
    backfire_flags: Sequence[bool],
) -> tuple[bool, ...]:
    """Compute strict eligibility-gated Pareto nondominance (Section 50).

    A candidate is eligible iff ``signature_reversal_score > 0.0``,
    ``composite_signature_score > 0.0``, ``penalty`` is finite (not ``None``),
    and ``not discordant_signature_flag``. Dominance is evaluated strictly among
    eligible candidates.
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


eligible_signature_pareto_frontier = efficacy_gated_pareto_frontier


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
    """Score computational perturbation signature reversal with dual discordant-signature guards (full float64)."""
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
            Lifted.of(float(np.sum(inf_vals) / math.sqrt(len(inf_vals))))
            if inf_vals
            else Lifted.missing(MissingReason.NOT_EVALUATED)
        )
        ltp_lifted = (
            Lifted.of(float(-np.sum(ltp_vals) / math.sqrt(len(ltp_vals))))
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
            total_bf: float | None = float(pen_inf + pen_ltp)
            total_bf_lifted = Lifted.of(total_bf)
            net_val = float(eff_z - penalty_weight * total_bf)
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
            perm_p = Lifted.of(float((1 + int(np.sum(null_z >= eff_z))) / (n_perm + 1)))
        else:
            perm_p = Lifted.missing(MissingReason.NOT_EVALUATED)

        raw_rows.append(
            {
                "compound": str(comp),
                "n_target_genes": len(up_vals),
                "eff_z": eff_z,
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


score_dual_signature_reversal = score_dual_backfire_reversal

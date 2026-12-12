"""Negative-control calibration harness (VPVNP-Bridge-0 engineering pattern).

Verifies that core primitives never emit false positives on pure-null inputs,
never coerce missing panels or degenerate geometries to 0.0, and strictly
preserve BAR_INCREMENT == 0.
"""

from __future__ import annotations

import numpy as np

from enter_core.coloc.hyprcoloc import compute_hyprcoloc
from enter_core.ld.plink import kriging_ld_eps_op_coupled
from enter_core.meta.residualize import residualize_confounder_signature
from enter_core.perturbation.dual_backfire import (
    efficacy_gated_pareto_frontier,
    score_dual_backfire_reversal,
)
from enter_core.types import BAR_INCREMENT


def run_negative_control_suite() -> dict[str, bool]:
    """Execute the deterministic VPVNP-Bridge-0 negative-control assertions.

    Returns a dictionary of check names to booleans; raises AssertionError on
    any invariant violation when called from CI or unit tests.
    """
    checks: dict[str, bool] = {}

    # 1. BAR_INCREMENT lock
    checks["bar_increment_zero"] = BAR_INCREMENT == 0

    # 2. Pure-null second trait must not inflate HyPrColoc pp_coloc
    snps = ["rs0", "rs1", "rs2", "rs3", "rs4"]
    betas = np.array([[0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    ses = np.full((2, 5), 0.05)
    hc = compute_hyprcoloc(betas, ses, snps, ["StrongTrait", "PureNullTrait"])
    checks["hyprcoloc_pure_null_low"] = (not hc.pp_coloc.is_missing) and (hc.pp_coloc.unwrap() < 0.05)

    # 3. Missing backfire panel must fail closed (not coerce penalty to 0.0)
    rng = np.random.default_rng(5001)
    panel = {
        "Unscreened": {"G1": 3.0, "G2": 2.8, "G3": 2.5},
        "ScreenedSafe": {"G1": 2.0, "G2": 1.8, "G3": 1.6, "INF1": -0.5, "LTP1": 1.2},
    }
    rows = {
        r.compound: r
        for r in score_dual_backfire_reversal(panel, ["G1", "G2", "G3"], ["INF1"], ["LTP1"], n_perm=100, rng=rng)
    }
    unscr = rows["Unscreened"]
    checks["backfire_missing_not_zero"] = (
        (not unscr.backfire_screen_complete)
        and (unscr.total_backfire_penalty is None)
        and unscr.net_guarded_score.is_missing
        and (not unscr.pareto_optimal)
    )

    # 4. Toxic / disqualified compound must never knock a safe compound off Pareto frontier
    pf = efficacy_gated_pareto_frontier(
        efficacies=[5.0, 2.5],
        penalties=[0.1, 0.2],
        net_scores=[4.8, 2.2],
        backfire_flags=[True, False],
    )
    checks["pareto_toxic_non_dominance"] = pf == (False, True)

    # 5. Degenerate Kriging LD must return None / Lifted.missing, never 0.0
    kr = kriging_ld_eps_op_coupled(np.eye(3), np.array([1.0, 2.0, 3.0]), r_thr=0.50)
    checks["kriging_uncoupled_missing"] = (kr.eps_op_coupled is None) and kr.eps_op_coupled_lifted.is_missing

    # 6. Under-powered residualizer must fail closed (no un-residualized Z leakage)
    res = residualize_confounder_signature({"G1": 3.0, "G2": -2.0}, {"G1": 1.0, "G2": 0.5}, rng=rng)
    checks["residualize_underpowered_empty"] = (not res.residualized) and (res.residualized_z == {})

    return checks

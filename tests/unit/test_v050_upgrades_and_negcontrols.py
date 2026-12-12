"""Unit tests for enter_core v0.5.0 P0/P1 fixes and VPVNP-Bridge-0 negative controls."""

from __future__ import annotations

import unittest
import numpy as np

import enter_core
from enter_core.coloc.hyprcoloc import compute_hyprcoloc, compute_hyprcoloc_result
from enter_core.ld.plink import kriging_ld_eps_op_coupled
from enter_core.meta.residualize import residualize_confounder_signature
from enter_core.perturbation.dual_backfire import (
    efficacy_gated_pareto_frontier,
    score_dual_backfire_reversal,
)
from enter_core.testing.negative_controls import run_negative_control_suite


class TestV050UpgradesAndNegativeControls(unittest.TestCase):
    def test_version_is_050(self) -> None:
        self.assertEqual(enter_core.__version__, "0.5.0")
        self.assertEqual(enter_core.BAR_INCREMENT, 0)

    def test_negative_control_suite_all_pass(self) -> None:
        checks = run_negative_control_suite()
        for name, ok in checks.items():
            self.assertTrue(ok, f"Negative control failed: {name}")

    def test_hyprcoloc_pure_null_vs_shared_and_result_envelope(self) -> None:
        snps = ["rs0", "rs1", "rs2", "rs3", "rs4"]
        ses = np.full((2, 5), 0.05)

        # Trait 1 strong (Z=10), Trait 2 exact zero everywhere -> must NOT colocalize
        betas_null = np.array([[0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        out_null = compute_hyprcoloc(betas_null, ses, snps, ["T1", "T2"])
        self.assertLess(out_null.pp_coloc.unwrap(), 0.05)
        self.assertGreater(out_null.pp_single_trait_max.unwrap(), 0.90)

        # Both traits strong at rs0 -> must colocalize strongly
        betas_shared = np.array([[0.5, 0.0, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0, 0.0]])
        res_env = compute_hyprcoloc_result(betas_shared, ses, snps, ["T1", "T2"])
        self.assertGreater(res_env.value.pp_coloc.unwrap(), 0.99)
        self.assertEqual(res_env.provenance.claim_id, "COLOC.HYPRCOLOC")

    def test_kriging_schur_and_degenerate_missingness(self) -> None:
        # Uncoupled identity matrix -> coupled eps_op must be None / Lifted.missing, NEVER 0.0
        kr = kriging_ld_eps_op_coupled(np.eye(4), np.array([2.0, -1.0, 0.5, 3.0]), r_thr=0.20)
        self.assertIsNone(kr.eps_op_coupled)
        self.assertTrue(kr.eps_op_coupled_lifted.is_missing)

        # Non-finite Z -> both global and coupled must be None / Lifted.missing
        kr_nan = kriging_ld_eps_op_coupled(np.eye(3), np.array([1.0, np.nan, 2.0]))
        self.assertIsNone(kr_nan.eps_op_global)
        self.assertTrue(kr_nan.eps_op_global_lifted.is_missing)

    def test_dual_backfire_missing_panel_and_toxic_non_dominance(self) -> None:
        rng = np.random.default_rng(5002)
        panel = {
            "UnscreenedHigh": {"G1": 4.0, "G2": 3.5, "G3": 3.0},
            "ToxicHigh": {"G1": 5.0, "G2": 5.0, "G3": 5.0, "INF": 3.5, "LTP": -0.1},
            "SafeGood": {"G1": 2.2, "G2": 2.0, "G3": 1.8, "INF": -0.5, "LTP": 1.0},
        }
        rows = {
            r.compound: r
            for r in score_dual_backfire_reversal(panel, ["G1", "G2", "G3"], ["INF"], ["LTP"], n_perm=100, rng=rng)
        }
        self.assertFalse(rows["UnscreenedHigh"].backfire_screen_complete)
        self.assertIsNone(rows["UnscreenedHigh"].total_backfire_penalty)
        self.assertTrue(rows["UnscreenedHigh"].net_guarded_score.is_missing)
        self.assertFalse(rows["UnscreenedHigh"].pareto_optimal)

        self.assertTrue(rows["ToxicHigh"].backfire_flag)
        self.assertFalse(rows["ToxicHigh"].pareto_optimal)
        self.assertTrue(rows["SafeGood"].pareto_optimal)

        # Direct Pareto check: toxic compound with higher eff and lower penalty must NOT dominate safe compound
        pf = efficacy_gated_pareto_frontier([6.0, 2.0], [0.05, 0.2], [5.9, 1.7], [True, False])
        self.assertEqual(pf, (False, True))

    def test_residualize_huber_robustness_and_fail_closed(self) -> None:
        rng = np.random.default_rng(5003)
        # Under-powered (< 6 shared) -> empty residualized_z
        small = residualize_confounder_signature({"A": 2.0, "B": -1.0}, {"A": 0.5, "B": -0.5}, rng=rng)
        self.assertFalse(small.residualized)
        self.assertEqual(small.residualized_z, {})

        # Single extreme outlier should not destroy Huber slope
        conf = {f"G{i}": float(i - 10) for i in range(20)}
        dis = {g: 0.5 * v for g, v in conf.items()}
        dis["G19"] = -100.0  # massive outlier
        res_huber = residualize_confounder_signature(dis, conf, robust=True, n_boot=0, rng=rng)
        res_ols = residualize_confounder_signature(dis, conf, robust=False, n_boot=0, rng=rng)
        self.assertEqual(res_huber.estimator, "huber_irls")
        self.assertLess(abs(res_huber.slope.unwrap() - 0.5), abs(res_ols.slope.unwrap() - 0.5))


if __name__ == "__main__":
    unittest.main()

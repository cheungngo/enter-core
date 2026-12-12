import inspect
import unittest

import numpy as np

import enter_core
from enter_core.combine import finite_sample_op_bound
from enter_core.lint import format_sarif, lint_python_source
from enter_core.meta import moment_quotient_outlier_screen, relative_sign_cancellation_audit
from enter_core.numerics import block_diagonal_r_paving, kl_chernoff_sequential_pvalue
from enter_core.ranking import cutoff_stability_certificate
from enter_core.types import FlagCode


class TestV030AuditFixes(unittest.TestCase):
    def test_supply_chain_markers_and_api_snapshot(self) -> None:
        self.assertEqual(enter_core.__version__, "0.5.0")
        self.assertEqual(enter_core.__distribution__, "enter-core")
        self.assertEqual(enter_core.__maintainer__, "Ngo Cheung")
        self.assertEqual(enter_core.BAR_INCREMENT, 0)
        for name in (
            "acat",
            "score_l1000_reversal",
            "kl_chernoff_sequential_pvalue",
            "chebyshev_spectral_screen",
            "cutoff_stability_certificate",
            "seesaw_coloc_power_budget",
            "block_diagonal_r_paving",
            "finite_sample_op_bound",
            "moment_quotient_outlier_screen",
            "relative_sign_cancellation_audit",
        ):
            self.assertTrue(callable(getattr(enter_core, name)))
            self.assertIsNotNone(inspect.signature(getattr(enter_core, name)))

    def test_besag_clifford_null_type1_control(self) -> None:
        """Under H0, Besag-Clifford sequential p-value must satisfy P(p <= 0.05) <= 0.05 (within MC SE)."""
        rng = np.random.default_rng(2026)
        n_trials = 200
        rejects = 0
        for _ in range(n_trials):
            obs = float(rng.standard_normal())
            res = kl_chernoff_sequential_pvalue(
                obs,
                lambda r: float(r.standard_normal()),
                rng=rng,
                alpha=0.05,
                max_draws=200,
                futility_hits=10,
            )
            if res.value.pvalue.p <= 0.05:
                rejects += 1
        rate = rejects / n_trials
        self.assertLessEqual(rate, 0.10, f"Sequential Type I rate inflated: {rate}")

    def test_no_silent_zero_on_degenerate_denominators(self) -> None:
        # All-zero effects -> Lifted.missing, NOT 0.0
        r_zero = relative_sign_cancellation_audit([0.0, 0.0, 0.0])
        self.assertTrue(r_zero.value.cancellation_ratio.is_missing)

        # Identical betas -> zero residual variance -> Lifted.missing, NOT 0.0
        r_const = moment_quotient_outlier_screen(np.array([1.0, 1.0, 1.0, 1.0]), np.ones(4))
        self.assertTrue(r_const.value.kurtosis_quotient.is_missing)

    def test_cutoff_ties_and_block_boundaries_and_op_norm_sigma(self) -> None:
        r_tie = cutoff_stability_certificate([5.0, 3.0, 3.0, 1.0], top_k=2, perturbation_radius=0.0)
        self.assertTrue(r_tie.value.has_tie_at_boundary)
        self.assertFalse(r_tie.value.certified_stable)
        self.assertTrue(r_tie.has_flag(FlagCode.CUTOFF_UNSTABLE))

        R = np.full((6, 6), 0.7)
        np.fill_diagonal(R, 1.0)
        pave = block_diagonal_r_paving(R, block_boundaries=[2, 5], lambda_pave=0.05)
        self.assertEqual(pave.value.block_sizes, (2, 3, 1))

        b1 = finite_sample_op_bound(10, 500, op_norm_sigma=1.0).value.op_bound
        b2 = finite_sample_op_bound(10, 500, op_norm_sigma=3.0).value.op_bound
        self.assertAlmostEqual(b2, 3.0 * b1, places=12)

    def test_extended_ast_rules_and_sarif(self) -> None:
        bad_code = "\n".join(
            [
                "from collections import defaultdict",
                "d = defaultdict(int)",
                "a = df.where(cond, 0)",
                "b = s.mask(s.isna(), 0)",
                "c = np.ma.filled(arr, 0)",
                "e = getattr(obj, 'x', 0)",
                "f = max(xs, default=0)",
            ]
        )
        vs = lint_python_source(bad_code, path="bad.py")
        rule_ids = {v.rule_id for v in vs}
        for expected in (
            "DEFAULTDICT_ZERO",
            "PANDAS_WHERE_ZERO",
            "PANDAS_MASK_ZERO",
            "MA_FILLED_ZERO",
            "GETATTR_ZERO",
            "EXTREMUM_DEFAULT_ZERO",
        ):
            self.assertIn(expected, rule_ids)
        sarif = format_sarif(vs)
        self.assertEqual(sarif["version"], "2.1.0")

        # Preceding-line allow comment suppresses violation
        ok_code = "# enter-lint-allow\na = df.where(cond, 0)\n"
        self.assertEqual(lint_python_source(ok_code, path="ok.py"), [])


if __name__ == "__main__":
    unittest.main()

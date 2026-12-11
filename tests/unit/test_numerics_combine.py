import unittest

import numpy as np

from enter_core.combine import (
    acat,
    correlated_stouffer,
    estimate_sigma_op_bound_block_bootstrap,
    gene_ld_sensitivity_eps,
    hellinger_covariance_stability,
    hs_op_gap_diagnostic,
    simes,
    weyl_stouffer_interval,
)
from enter_core.governance.strict_json import dumps_strict
from enter_core.numerics import (
    kl_chernoff_tail_bound,
    nearest_correlation_higham,
    signed_matrix_singularity_guard,
    spectral_paving_regularize,
)
from enter_core.types import FlagCode, PValue


class TestNumerics(unittest.TestCase):
    def test_spectral_paving_monotone(self) -> None:
        R = np.array([[1.0, 0.95, 0.90], [0.95, 1.0, 0.95], [0.90, 0.95, 1.0]])
        res = spectral_paving_regularize(R, lambda_pave=0.1)
        self.assertTrue(res.value.monotone_reduced)
        self.assertLess(res.value.cond_after, res.value.cond_before)
        self.assertTrue(res.has_flag(FlagCode.SPECTRAL_PAVED))

    def test_singularity_guard(self) -> None:
        bad = np.array([[1.0, 1.0], [1.0, 1.0]])
        res = signed_matrix_singularity_guard(bad)
        self.assertFalse(res.value.is_safe)
        self.assertTrue(res.has_flag(FlagCode.SINGULARITY_GUARD_TRIGGERED))

    def test_kl_chernoff_tail_bound(self) -> None:
        res = kl_chernoff_tail_bound(k=20, n=100, p0=0.05)
        self.assertGreater(res.value.kl_divergence, 0.0)
        self.assertLess(res.value.log_tail_bound, -10.0)


class TestCombine(unittest.TestCase):
    def test_acat_z50_json_export(self) -> None:
        pvs = [PValue.from_z(50.0), PValue.from_p(0.25), PValue.from_p(0.9999)]
        res = acat(pvs)
        self.assertTrue(res.has_flag(FlagCode.HIGH_P_CAPPED))
        self.assertEqual(res.value.n_capped_high, 1)
        txt = dumps_strict(res)
        self.assertIn("enter_core/acat@1", txt)

    def test_simes(self) -> None:
        res = simes([PValue.from_p(0.01), PValue.from_p(0.20), PValue.from_p(0.50)])
        self.assertAlmostEqual(res.value.pvalue.p, 0.03, places=12)

    def test_correlated_stouffer_and_weyl(self) -> None:
        S = np.array([[1.0, 0.4], [0.4, 1.0]])
        res = correlated_stouffer([3.0, 2.5], sigma=S)
        self.assertTrue(res.value.directional)
        self.assertAlmostEqual(res.value.z_combined or 0.0, 5.5 / np.sqrt(2.8), places=10)

        wres = weyl_stouffer_interval([3.0, 2.5], S, sigma_op_bound=0.1, q_b=0.95, alpha=0.05)
        self.assertTrue(wres.value.directional)
        self.assertAlmostEqual(wres.value.unconditional_size_bound, 0.10, places=12)
        self.assertLessEqual(wres.value.p_interval[0].logp, wres.value.p_point.logp)
        self.assertLessEqual(wres.value.p_point.logp, wres.value.p_interval[1].logp)

        # Fallback to ACAT when bound collapses variance
        wfall = weyl_stouffer_interval([3.0, 2.5], S, sigma_op_bound=2.0)
        self.assertFalse(wfall.value.directional)
        self.assertTrue(wfall.has_flag(FlagCode.ACAT_FALLBACK))

        # Block bootstrap rejects row-iid singleton blocks
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(20, 3))
        with self.assertRaises(ValueError):
            estimate_sigma_op_bound_block_bootstrap(Z, blocks=np.arange(20), rng=rng)
        b, lin = estimate_sigma_op_bound_block_bootstrap(Z, blocks=np.repeat(np.arange(4), 5), rng=rng, n_boot=30)
        self.assertGreaterEqual(b, 0.0)
        self.assertTrue(len(lin) >= 1)

        # Manuscript diagnostics
        self.assertGreater(gene_ld_sensitivity_eps([1.0, 1.0], S, 0.1), 0.0)
        self.assertGreaterEqual(hs_op_gap_diagnostic(np.eye(3)), 1.0)
        self.assertAlmostEqual(hellinger_covariance_stability(100, 4), 0.2)


if __name__ == "__main__":
    unittest.main()

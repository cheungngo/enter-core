import json
import math
import unittest
from pathlib import Path

import numpy as np
import sympy as sp

from enter_core.combine import acat
from enter_core.meta import PoolModel, pool_effects
from enter_core.multitest import AdjustMethod, adjust_pvalues
from enter_core.numerics import nearest_correlation_higham
from enter_core.spatial import cr2_cluster_se
from enter_core.testing import make_sample_effect
from enter_core.types import PValue


class TestReferenceSuite(unittest.TestCase):
    def test_acat_vs_mpmath_50digits(self) -> None:
        ref_path = Path(__file__).resolve().parents[2] / "reference_data" / "mpmath_acat.json"
        data = json.loads(ref_path.read_text(encoding="utf-8"))
        for case in data["cases"]:
            pvs = [PValue(lp) for lp in case["logps"]]
            res = acat(pvs, weights=case["weights"], p_max=0.999999)
            got = res.value.pvalue.logp
            exp = case["expected_logp"]
            rel_err = abs(got - exp) / max(1.0, abs(exp))
            self.assertLessEqual(rel_err, 1e-12, f"Case {case['name']} failed: got={got}, exp={exp}")

    def test_weyl_inequality_sympy_and_grid(self) -> None:
        # Symbolic verification: if ||E||_op <= b, |w^T E w| <= b ||w||_2^2
        v_hat, b, w2 = sp.symbols("v_hat b w2", positive=True)
        v_lo = v_hat - b * w2
        v_hi = v_hat + b * w2
        self.assertEqual(sp.simplify(v_hi - v_lo), 2 * b * w2)
        # Numeric grid check over 50 random symmetric perturbations
        rng = np.random.default_rng(101)
        for _ in range(50):
            A = rng.normal(size=(4, 4))
            E = 0.5 * (A + A.T)
            b_op = float(np.linalg.norm(E, ord=2))
            w = rng.uniform(0.1, 2.0, size=4)
            self.assertLessEqual(abs(float(w @ E @ w)), b_op * float(np.dot(w, w)) + 1e-12)

    def test_padjust_exact_reference(self) -> None:
        # Matches R p.adjust(c(0.001, 0.01, 0.04, 0.20), method=...)
        pvs = [PValue.from_p(x) for x in (0.001, 0.01, 0.04, 0.20)]
        bh = [pv.p for pv in adjust_pvalues(pvs, method=AdjustMethod.BH).value.adjusted]
        expected_bh = [0.004, 0.02, 0.05333333333333334, 0.20]
        for g, e in zip(bh, expected_bh):
            self.assertAlmostEqual(g, e, places=12)

        holm = [pv.p for pv in adjust_pvalues(pvs, method=AdjustMethod.HOLM).value.adjusted]
        expected_holm = [0.004, 0.03, 0.08, 0.20]
        for g, e in zip(holm, expected_holm):
            self.assertAlmostEqual(g, e, places=12)

    def test_higham_psd_properties(self) -> None:
        bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
        res = nearest_correlation_higham(bad)
        M = res.value.matrix
        self.assertTrue(np.allclose(np.diag(M), 1.0, atol=1e-12))
        self.assertGreaterEqual(float(np.linalg.eigvalsh(M)[0]), -1e-10)

    def test_meta_pooling_analytic_reference(self) -> None:
        # Exact FE-IVW reference: betas=[1, 2], ses=[0.5, 0.5] -> mu=1.5, se=0.5/sqrt(2)
        e1 = make_sample_effect(beta=1.0, se=0.5)
        e2 = make_sample_effect(beta=2.0, se=0.5)
        res = pool_effects([e1, e2], model=PoolModel.FE_IVW)
        self.assertAlmostEqual(res.value.beta, 1.5, places=12)
        self.assertAlmostEqual(res.value.se, 0.5 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(res.value.heterogeneity.q_stat, 2.0, places=12)

    def test_cr2_satterthwaite_balanced_exact(self) -> None:
        # For intercept-only balanced G clusters of size m, exact Satterthwaite df = G - 1
        G, m = 6, 5
        n = G * m
        X = np.ones((n, 1))
        rng = np.random.default_rng(77)
        y = rng.normal(size=n)
        clusters = np.repeat(np.arange(G), m)
        res = cr2_cluster_se(X, y, donor_clusters=clusters)
        self.assertAlmostEqual(float(res.value.df_satterthwaite[0]), float(G - 1), places=10)


if __name__ == "__main__":
    unittest.main()

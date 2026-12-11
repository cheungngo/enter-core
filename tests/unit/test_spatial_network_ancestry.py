import unittest

import numpy as np

from enter_core.cross_ancestry import cross_ancestry_jaccard_nulls, deattenuated_rg, rank1_lrt
from enter_core.network import besag_clifford_rewiring_null
from enter_core.spatial import (
    ScaleMethod,
    clipped_voronoi_weights,
    cr2_cluster_se,
    huber_irls,
    morans_i_per_section,
    wild_cluster_bootstrap,
)
from enter_core.testing import make_block_ld


class TestSpatial(unittest.TestCase):
    def test_voronoi_ordered_per_section(self) -> None:
        rng = np.random.default_rng(11)
        c1 = rng.uniform(0, 10, size=(20, 2))
        c2 = rng.uniform(0, 10, size=(20, 2))
        coords = np.vstack([c1, c2])
        secs = ["S1"] * 20 + ["S2"] * 20
        res = clipped_voronoi_weights(coords, section_ids=secs)
        self.assertEqual(res.value.n_used, 40)
        self.assertAlmostEqual(float(np.sum(res.value.weights)), 1.0, places=10)
        self.assertEqual(set(res.value.per_section_percolation.keys()), {"S1", "S2"})
        # Duplicate coords raise
        dup = coords.copy()
        dup[1] = dup[0]
        with self.assertRaises(ValueError):
            clipped_voronoi_weights(dup, section_ids=secs)

    def test_huber_irls_and_cr2(self) -> None:
        rng = np.random.default_rng(19)
        n = 60
        x = rng.normal(size=n)
        X = np.column_stack([np.ones(n), x])
        y = 1.0 + 2.0 * x + rng.normal(0, 0.3, size=n)
        y[0] = 50.0  # outlier
        h = huber_irls(X, y, scale_method=ScaleMethod.PROPOSAL_2)
        self.assertTrue(h.value.converged)
        self.assertAlmostEqual(float(h.value.coef[1]), 2.0, delta=0.25)

        donors = np.repeat(np.arange(6), 10)
        c = cr2_cluster_se(X, y, donor_clusters=donors, weights=h.value.effective_weights)
        self.assertEqual(c.value.n_clusters, 6)
        self.assertTrue(np.all(c.value.df_satterthwaite > 0.0))

    def test_wild_bootstrap(self) -> None:
        rng = np.random.default_rng(23)
        X = np.column_stack([np.ones(48), rng.normal(size=48)])
        y = 0.5 + 1.2 * X[:, 1] + rng.normal(0, 0.5, size=48)
        clusters = np.repeat(np.arange(8), 6)
        res = wild_cluster_bootstrap(X, y, clusters=clusters, param_index=1, rng=rng, n_boot=99)
        self.assertEqual(res.value.weight_scheme, "webb")  # G=8 < 12 -> Webb
        self.assertLess(res.value.pvalue.p, 0.1)

    def test_morans_i(self) -> None:
        rng = np.random.default_rng(29)
        coords = rng.uniform(0, 10, size=(30, 2))
        resid = coords[:, 0] + rng.normal(0, 0.2, size=30)
        res = morans_i_per_section(coords, resid, section_ids=["S1"] * 30, rng=rng, n_boot=49)
        self.assertGreater(res.value.per_section["S1"].moran_i, 0.2)


class TestNetwork(unittest.TestCase):
    def test_besag_clifford_rewiring(self) -> None:
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4), (2, 5)]
        rng = np.random.default_rng(31)
        res = besag_clifford_rewiring_null(
            edges, lambda es: float(sum(u + v for u, v in es)), rng=rng, n_draws=30, k_steps=20
        )
        self.assertEqual(len(res.value.null_scores), 30)
        self.assertGreater(res.value.acceptance_rate, 0.0)


class TestCrossAncestry(unittest.TestCase):
    def test_jaccard_nulls(self) -> None:
        ld_a = make_block_ld(3, 6, 0.5)
        ld_b = make_block_ld(3, 6, 0.3)
        rng = np.random.default_rng(37)
        za = rng.normal(0, 2.0, size=18)
        zb = za + rng.normal(0, 0.5, size=18)
        res = cross_ancestry_jaccard_nulls(
            za, zb, ld_a=ld_a, ld_b=ld_b, n_by_ancestry={"ANC_A": 5000, "ANC_B": 3000}, top_k=5, rng=rng, n_draws=40
        )
        self.assertIn("1.0x", res.value.sensitivity_grid)

    def test_rank1_lrt(self) -> None:
        rng = np.random.default_rng(41)
        u = np.array([1.0, 2.0, -1.5, 0.5])
        v = np.array([0.8, 1.2, 0.6])
        B = np.outer(u, v) + rng.normal(0, 0.05, size=(4, 3))
        S = np.full((4, 3), 0.05)
        res = rank1_lrt(B, S, rng=rng, n_boot=50)
        self.assertGreater(res.value.pvalue.p, 0.05)

    def test_deattenuated_rg(self) -> None:
        rng = np.random.default_rng(43)
        true_b = rng.normal(0, 0.5, size=40)
        ba = true_b + rng.normal(0, 0.1, size=40)
        bb = true_b + rng.normal(0, 0.1, size=40)
        sa = np.full(40, 0.1)
        sb = np.full(40, 0.1)
        res = deattenuated_rg(ba, sa, bb, sb, blocks=np.repeat(np.arange(8), 5))
        self.assertGreater(res.value.rg.unwrap(), 0.7)
        self.assertIsNotNone(res.value.ci_95)


if __name__ == "__main__":
    unittest.main()

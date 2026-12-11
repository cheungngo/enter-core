import unittest

import numpy as np

from enter_core.methylation import check_probe_manifest, collapse_epicv2_probe_id
from enter_core.ontology import check_cone_compatibility, verify_obo_pin
from enter_core.perturbation import L1000SignConvention, score_l1000_reversal
from enter_core.ranking import cutoff_sweep, rank_stability


class TestRanking(unittest.TestCase):
    def test_ranking_metrics(self) -> None:
        a = ["G1", "G2", "G3", "G4"]
        b = ["G1", "G3", "G2", "G4"]
        res = rank_stability(a, b, rbo_p=0.8)
        self.assertGreater(res.value.rbo_extrapolated.unwrap(), res.value.rbo_truncated.unwrap())
        self.assertAlmostEqual(res.value.jaccard.unwrap(), 1.0)
        sw = cutoff_sweep({"G1": 3.0, "G2": 2.0, "G3": 1.0}, {"G1": 3.0, "G2": 1.0, "G3": 2.0}, [2, 3])
        self.assertEqual(set(sw.keys()), {2, 3})


class TestMethylationOntology(unittest.TestCase):
    def test_probe_manifest(self) -> None:
        self.assertEqual(collapse_epicv2_probe_id("cg00000029_TC21"), "cg00000029")
        ok = check_probe_manifest("EPICv2", n_probes=910000, qc_exclusions={"cross_reactive": 20075})
        self.assertTrue(ok.value.passed)
        bad_schema = check_probe_manifest("450K", n_probes=485512, probe_id_column_present=False)
        self.assertFalse(bad_schema.value.passed)

    def test_ontology_validation(self) -> None:
        ok, _, _ = verify_obo_pin()
        self.assertTrue(ok)
        res = check_cone_compatibility("CL:0000127", "UBERON:0000956")
        self.assertTrue(res.value.compatible)
        res_no = check_cone_compatibility("UBERON:0000178", "UBERON:0000956")
        self.assertFalse(res_no.value.compatible)
        with self.assertRaises(ValueError):
            check_cone_compatibility("UBERON:9999999", "UBERON:0000956")


class TestL1000(unittest.TestCase):
    def test_l1000_convention_and_nulls(self) -> None:
        sig = {f"G{i}": (1.5 if i < 6 else -1.5) for i in range(12)}
        # Opposite sign -> strong reversal -> NEGATIVE score (ADR-003)
        cmp = {f"G{i}": (-1.5 if i < 6 else 1.5) for i in range(12)}
        for i in range(12, 40):
            cmp[f"G{i}"] = float((i % 5) - 2) * 0.4
        bgs = [{f"G{i}": float(((i + b) % 3) - 1) for i in range(12)} for b in range(19)]
        rng = np.random.default_rng(123)
        res = score_l1000_reversal(
            sig, cmp, background_compounds=bgs, inter_gene_corr=0.05, rng=rng, n_gene_perm=50
        )
        self.assertEqual(res.value.sign_convention, L1000SignConvention.NEGATIVE_IS_REVERSAL)
        self.assertEqual(res.value.delta, 2.0)
        self.assertLess(res.value.score.unwrap(), 0.0)
        self.assertIsNotNone(res.value.p_compound_null)
        self.assertIsNotNone(res.value.p_gene_vif_null)


if __name__ == "__main__":
    unittest.main()

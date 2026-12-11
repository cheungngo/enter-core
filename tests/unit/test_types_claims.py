import math
import unittest

import numpy as np

from enter_core.claims import REGISTRY, ClaimStatus, generate_claims_table
from enter_core.types import (
    BAR_INCREMENT,
    ClinicalEvidence,
    EvidentiaryStatus,
    GateOutcome,
    GeneticTier,
    Lifted,
    MissingReason,
    MissingValueError,
    PValue,
    Provenance,
    lifted_mean,
    require_rng,
    spawn_rngs,
)


class TestTypesAndClaims(unittest.TestCase):
    def test_lifted_semantics_adr001(self) -> None:
        a = Lifted.of(2.5)
        b = Lifted.of(1.5)
        m1 = Lifted.missing(MissingReason.MISSING_INSTRUMENT)
        m2 = Lifted.missing(MissingReason.QC_FAIL)

        self.assertTrue((a + b).same_as(Lifted.of(4.0)))
        self.assertTrue((a - b).same_as(Lifted.of(1.0)))
        self.assertTrue((a * 2).same_as(Lifted.of(5.0)))
        self.assertTrue((a / 0.0).is_missing)
        self.assertEqual((a / 0.0).reasons, frozenset({MissingReason.DIVISION_BY_ZERO}))
        self.assertTrue(Lifted.of(float("nan")).is_missing)
        self.assertEqual(Lifted.of(float("inf")).reasons, frozenset({MissingReason.NON_FINITE}))

        comb = (a + m1) * m2
        self.assertTrue(comb.is_missing)
        self.assertEqual(comb.reasons, frozenset({MissingReason.MISSING_INSTRUMENT, MissingReason.QC_FAIL}))

        # Truthiness, ordering, equality, float() must raise
        with self.assertRaises(TypeError):
            bool(m1)
        with self.assertRaises(TypeError):
            bool(a)
        with self.assertRaises(TypeError):
            float(m1)
        with self.assertRaises(TypeError):
            _ = a == b
        with self.assertRaises(TypeError):
            _ = a < b
        with self.assertRaises(MissingValueError):
            m1.unwrap()
        # Unknown operand types raise
        with self.assertRaises(TypeError):
            _ = a + "abc"  # type: ignore[operator]
        with self.assertRaises(TypeError):
            _ = a + None  # type: ignore[operator]
        with self.assertRaises(ValueError):
            Lifted.missing()

    def test_lifted_mean_coverage(self) -> None:
        res = lifted_mean([Lifted.of(2.0), Lifted.missing(MissingReason.NOT_PROFILED), Lifted.of(4.0)], min_coverage=0.5)
        self.assertFalse(res.mean.is_missing)
        self.assertAlmostEqual(res.mean.unwrap(), 3.0)
        res_low = lifted_mean([Lifted.of(2.0), Lifted.missing(MissingReason.NOT_PROFILED)], min_coverage=0.8)
        self.assertTrue(res_low.mean.is_missing)
        self.assertIn(MissingReason.LOW_COVERAGE, res_low.mean.reasons)

    def test_pvalue_logspace_adr002(self) -> None:
        pv50 = PValue.from_z(50.0, two_sided=True)
        self.assertTrue(math.isfinite(pv50.logp))
        self.assertLess(pv50.logp, -1200.0)
        self.assertIn("log10p=", pv50.format_compact())
        with self.assertRaises(ValueError):
            PValue.from_p(0.0)
        with self.assertRaises(ValueError):
            PValue(0.1)

    def test_evidence_and_rng(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        prov = Provenance(claim_id="COLOC.GATE", function="test")
        ev = EvidentiaryStatus(tier=GeneticTier.H1_ASSOCIATION, gate=GateOutcome.FAILED, reasons=("x",), provenance=prov)
        ev2 = ev.attach_clinical(ClinicalEvidence("NCT001", "RCT", "positive"))
        self.assertEqual(ev2.tier, GeneticTier.H1_ASSOCIATION)
        self.assertEqual(len(ev2.clinical), 1)

        with self.assertRaises(TypeError):
            require_rng(None)
        rng = np.random.default_rng(42)
        kids = spawn_rngs(rng, 3)
        self.assertEqual(len(kids), 3)

    def test_claims_table_generation(self) -> None:
        md = generate_claims_table("markdown")
        tex = generate_claims_table("latex")
        self.assertIn("COMBINE.ACAT", md)
        self.assertIn(r"\begin{tabular}", tex)
        self.assertEqual(REGISTRY.require("COMBINE.ACAT").status, ClaimStatus.VALIDATED)


if __name__ == "__main__":
    unittest.main()

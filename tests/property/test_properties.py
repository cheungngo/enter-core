import json
import unittest

import numpy as np

from enter_core.combine import acat
from enter_core.governance import dumps_strict
from enter_core.meta import EAFKind, harmonise_alleles
from enter_core.multitest import AdjustMethod, adjust_pvalues
from enter_core.testing import make_sample_effect
from enter_core.types import Lifted, MissingReason, PValue


class TestProperties(unittest.TestCase):
    def test_lifted_algebra_laws(self) -> None:
        rng = np.random.default_rng(501)
        for _ in range(100):
            x, y = float(rng.normal()), float(rng.normal())
            lx, ly = Lifted.of(x), Lifted.of(y)
            self.assertTrue((lx + ly).same_as(ly + lx, tol=1e-12))
            self.assertTrue((lx * ly).same_as(ly * lx, tol=1e-12))
            m = Lifted.missing(MissingReason.NOT_PROFILED)
            self.assertTrue((lx + m).is_missing)
            self.assertTrue((m * ly).is_missing)

    def test_acat_monotonicity_and_invariance(self) -> None:
        rng = np.random.default_rng(502)
        for _ in range(50):
            logps = -rng.exponential(scale=8.0, size=6)
            pvs = [PValue(float(lp)) for lp in logps]
            base = acat(pvs).value.pvalue.logp
            # Permutation invariance
            perm = rng.permutation(6)
            p_perm = acat([pvs[i] for i in perm]).value.pvalue.logp
            self.assertAlmostEqual(base, p_perm, places=11)
            # Monotonicity: decreasing one p-value (more negative logp) cannot increase combined p
            smaller = list(pvs)
            smaller[0] = PValue(pvs[0].logp - 5.0)
            p_small = acat(smaller).value.pvalue.logp
            self.assertLessEqual(p_small, base + 1e-11)

    def test_harmonise_idempotence_and_involution(self) -> None:
        pairs = [("A", "G"), ("G", "A"), ("T", "C"), ("C", "T")]
        for ea, oa in pairs:
            eff = make_sample_effect(ea=ea, oa=oa, beta=0.42, eaf=0.31, eaf_kind=EAFKind.EAF)
            h1 = harmonise_alleles(eff, "A", "G").value.effect
            assert h1 is not None
            # Idempotence
            h2 = harmonise_alleles(h1, "A", "G").value.effect
            assert h2 is not None
            self.assertAlmostEqual(h1.beta, h2.beta, places=12)
            self.assertAlmostEqual(h1.eaf or 0.0, h2.eaf or 0.0, places=12)
            # Flip involution: harmonise to (G, A) then back to (A, G)
            hf = harmonise_alleles(h1, "G", "A").value.effect
            assert hf is not None
            hb = harmonise_alleles(hf, "A", "G").value.effect
            assert hb is not None
            self.assertAlmostEqual(hb.beta, h1.beta, places=12)

    def test_bh_monotonicity_and_json_roundtrip(self) -> None:
        rng = np.random.default_rng(503)
        for _ in range(30):
            vals = np.sort(rng.uniform(1e-6, 0.9, size=10))
            pvs = [PValue.from_p(float(v)) for v in vals]
            res = adjust_pvalues(pvs, method=AdjustMethod.BH)
            adj_lp = [pv.logp for pv in res.value.adjusted]
            for a, b in zip(adj_lp, adj_lp[1:]):
                self.assertLessEqual(a, b + 1e-12)
            parsed = json.loads(dumps_strict(res))
            self.assertEqual(parsed["schema"], "enter_core/multitest@1")


if __name__ == "__main__":
    unittest.main()

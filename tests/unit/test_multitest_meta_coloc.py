import unittest

import numpy as np

from enter_core.coloc import AssociationOut, HeidiInput, coloc_power, promote_h1_to_h2
from enter_core.experimental import glassy_ld_jamming_diagnostic
from enter_core.types import ExperimentalWarning
from enter_core.ld import MeffMethod, effective_num_tests
from enter_core.meta import (
    AlleleRelation,
    AmbiguousPalindromeError,
    EAFKind,
    IncompatibleAllelesError,
    MolecularLayer,
    PoolModel,
    cascade_holonomy_audit,
    classify_alleles,
    harmonise_alleles,
    pool_effects,
)
from enter_core.multitest import AdjustMethod, FamilyDependence, WithinDependence, adjust_pvalues, bb2014
from enter_core.testing import make_ar1_ld, make_sample_effect
from enter_core.types import FlagCode, GateOutcome, GeneticTier, Lifted, MissingReason, PValue, Provenance, Result


class TestMultitest(unittest.TestCase):
    def test_bb2014_modes(self) -> None:
        fams = {
            "f1": [PValue.from_p(1e-5), PValue.from_p(0.2)],
            "f2": [PValue.from_p(0.4), PValue.from_p(0.8)],
            "f3": [PValue.from_p(0.5), PValue.from_p(0.9)],
        }
        r_ind = bb2014(fams, q1=0.05, q2=0.05, family_dependence=FamilyDependence.INDEPENDENT, within_dependence=WithinDependence.PRDS)
        self.assertEqual(r_ind.value.selected_families, ("f1",))
        self.assertEqual(r_ind.value.n_total_rejections, 1)

        r_arb = bb2014(fams, q1=0.05, q2=0.05, family_dependence=FamilyDependence.ARBITRARY, within_dependence=WithinDependence.ARBITRARY)
        self.assertTrue(r_arb.has_flag(FlagCode.CONSERVATIVE_ARBITRARY_DEP))

        # Fix B3: partial screen_pvalues raises
        with self.assertRaises(ValueError):
            bb2014(fams, screen_pvalues={"f1": PValue.from_p(1e-4)})


class TestMeta(unittest.TestCase):
    def test_harmonise_fixes_h1_h2_h3(self) -> None:
        # H1: incompatible raises
        with self.assertRaises(IncompatibleAllelesError):
            classify_alleles("A", "G", "A", "C")
        # H2: swap flips beta and EAF
        e = make_sample_effect(ea="G", oa="A", beta=0.3, eaf=0.2, eaf_kind=EAFKind.EAF)
        h = harmonise_alleles(e, "A", "G")
        self.assertTrue(h.value.flipped)
        self.assertAlmostEqual(h.value.effect.beta, -0.3)  # type: ignore[union-attr]
        self.assertAlmostEqual(h.value.effect.eaf, 0.8)    # type: ignore[union-attr]
        # H3: MAF rejected on palindrome
        ep = make_sample_effect(ea="A", oa="T", beta=0.2, eaf=0.2, eaf_kind=EAFKind.MAF)
        with self.assertRaises(AmbiguousPalindromeError):
            harmonise_alleles(ep, "A", "T", ref_eaf=0.2, ref_eaf_kind=EAFKind.EAF)
        hd = harmonise_alleles(ep, "A", "T", ref_eaf=0.2, ref_eaf_kind=EAFKind.EAF, on_ambiguous="drop")
        self.assertTrue(hd.value.dropped)

    def test_pooling_fixes_h4_h5_h6_and_oai140(self) -> None:
        e1 = make_sample_effect(beta=0.20, se=0.05, n_samples=20)
        e2 = make_sample_effect(beta=0.30, se=0.06, n_samples=200)
        e3 = make_sample_effect(beta=0.25, se=0.05, n_samples=200)
        # H4: corr with non-GLS raises
        with self.assertRaises(ValueError):
            pool_effects([e1, e2], model=PoolModel.FE_IVW, corr=np.eye(2))
        # H6: cross-layer pooling raises
        e_pqtl = make_sample_effect(beta=0.25, se=0.05, layer=MolecularLayer.PQTL)
        with self.assertRaises(ValueError):
            pool_effects([e1, e_pqtl], model=PoolModel.FE_IVW)
        # Oai140 small-sample flag
        res = pool_effects([e1, e2, e3], model=PoolModel.RE_PM_HKSJ, min_study_n=30)
        self.assertTrue(res.has_flag(FlagCode.SMALL_SAMPLE_FLOOR))
        self.assertIsNotNone(res.value.pred_interval_95)

    def test_cascade_holonomy_audit(self) -> None:
        e_eqtl = make_sample_effect(beta=0.2, layer=MolecularLayer.EQTL)
        e_pqtl = make_sample_effect(beta=-0.1, layer=MolecularLayer.PQTL)
        res = cascade_holonomy_audit([e_pqtl, e_eqtl])
        self.assertFalse(res.value.consistent_direction)
        self.assertEqual(res.value.n_sign_inversions, 1)


class TestLD(unittest.TestCase):
    def test_meff_methods(self) -> None:
        R = make_ar1_ld(8, 0.7)
        for m in (MeffMethod.LI_JI, MeffMethod.GAO, MeffMethod.GALWEY):
            res = effective_num_tests(R, method=m)
            self.assertGreaterEqual(res.value.m_eff, 1.0)
            self.assertLessEqual(res.value.m_eff, 8.0)


class TestColoc(unittest.TestCase):
    def test_coloc_power(self) -> None:
        res = coloc_power(0.10, 0.85)
        self.assertTrue(res.value.well_powered)
        self.assertAlmostEqual(res.value.pp_h3_plus_h4, 0.95)

    def test_coloc_gate_fixes_l1_l4_and_experimental(self) -> None:
        prov = Provenance(claim_id="COMBINE.ACAT", function="test")
        assoc_ok = Result(AssociationOut("SLC38A3", True, 1e-4), (), prov, "enter_core/assoc@1")
        assoc_no = Result(AssociationOut("SLC38A3", False, 0.5), (), prov, "enter_core/assoc@1")

        # L2: unestablished -> H0
        r0 = promote_h1_to_h2(association=assoc_no, smr_fdr=0.01, f_stat=20.0, heidi=HeidiInput(0.5, 5), pp_h4=0.9, cone_compatible=True)
        self.assertEqual(r0.value.tier, GeneticTier.H0_NO_EVIDENCE)

        # L1: float cone_compatible raises
        with self.assertRaises(TypeError):
            promote_h1_to_h2(association=assoc_ok, smr_fdr=0.01, f_stat=20.0, heidi=HeidiInput(0.5, 5), pp_h4=0.9, cone_compatible=1.0)  # type: ignore[arg-type]

        # L3: cohort policy
        r_rep = promote_h1_to_h2(
            association=assoc_ok, smr_fdr=0.01, f_stat=20.0, heidi=HeidiInput(0.5, 5),
            pp_h4=0.9, cone_compatible=True, replicated_in=set(), replication_policy={"SLC38A3": {"FinnGen_R12"}}
        )
        self.assertEqual(r_rep.value.gate, GateOutcome.FAILED)

        # L4: HEIDI min SNPs -> UNDETERMINED
        r_heidi = promote_h1_to_h2(association=assoc_ok, smr_fdr=0.01, f_stat=20.0, heidi=HeidiInput(0.5, 2), pp_h4=0.9, cone_compatible=True)
        self.assertEqual(r_heidi.value.gate, GateOutcome.UNDETERMINED)

        # ADR-005: ExperimentalResult refused at runtime
        with self.assertWarns(ExperimentalWarning):
            exp = glassy_ld_jamming_diagnostic(make_ar1_ld(4, 0.5))
        with self.assertRaises(TypeError):
            promote_h1_to_h2(association=exp, smr_fdr=0.01, f_stat=20.0, heidi=HeidiInput(0.5, 5), pp_h4=0.9, cone_compatible=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

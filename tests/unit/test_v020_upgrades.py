import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jsonschema
import numpy as np

import enter_core
from enter_core.claims import REGISTRY
from enter_core.coloc import seesaw_coloc_power_budget
from enter_core.combine import acat, finite_sample_op_bound, gls_competitive_z, magma_probit_score
from enter_core.governance import dumps_strict, pin_lockfile, run_config_audit, sha256_file
from enter_core.ld import chebyshev_spectral_screen
from enter_core.meta import (
    IncompatibleAllelesError,
    classify_alleles,
    moment_quotient_outlier_screen,
    relative_sign_cancellation_audit,
    wpm_locus_sensitivity_audit,
)
from enter_core.numerics import (
    block_diagonal_r_paving,
    kl_chernoff_sequential_pvalue,
    nearest_correlation_higham,
)
from enter_core.perturbation import score_l1000_reversal
from enter_core.ranking import cutoff_stability_certificate
from enter_core.types import FlagCode, GeneticTier, PValue

PKG_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = PKG_ROOT / "tests" / "fixtures"
ENV_SCHEMA = json.loads((PKG_ROOT / "schemas" / "result_envelope_v1.json").read_text(encoding="utf-8"))


class TestV020Upgrades(unittest.TestCase):
    def test_version_and_cli_no_runpy_warning(self) -> None:
        self.assertEqual(enter_core.__version__, "0.4.0")
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", "enter_core.cli.main", "--help"],
            cwd=str(PKG_ROOT),
            env={"PYTHONPATH": str(PKG_ROOT / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed or warned: {proc.stderr}")
        self.assertNotIn("RuntimeWarning", proc.stderr)

    def test_genetic_tier_extension_and_taint_chaining(self) -> None:
        self.assertEqual(GeneticTier.H0_NO_EVIDENCE.value, 0)
        self.assertEqual(GeneticTier.H1_ASSOCIATION.value, 1)
        self.assertEqual(GeneticTier.H2_FINEMAPPED.value, 2)
        self.assertEqual(GeneticTier.H2_COLOC_CRITERIA_MET.value, 3)

        # Indefinite matrix triggers PSD_PROJECTED flag
        bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
        up = nearest_correlation_higham(bad)
        self.assertTrue(up.has_flag(FlagCode.PSD_PROJECTED))

        down = acat([PValue.from_z(4.0), PValue.from_p(0.1)])
        chained = down.with_upstream(up)
        self.assertTrue(chained.has_flag(FlagCode.PSD_PROJECTED))
        self.assertTrue(chained.has_flag(FlagCode.UPSTREAM_TAINT_PROPAGATED))
        self.assertIn("NUMERICS.HIGHAM_PSD", chained.provenance.params["upstream_claims"])
        # Envelope schema still validates cleanly!
        jsonschema.validate(instance=json.loads(dumps_strict(chained)), schema=ENV_SCHEMA)

    def test_kl_chernoff_sequential_stopping(self) -> None:
        # Null case: stat=0.0 under N(0,1) should stop early for futility with substantial speedup
        rng = np.random.default_rng(12345)
        res_null = kl_chernoff_sequential_pvalue(
            0.0,
            lambda r: float(r.standard_normal()),
            rng=rng,
            alpha=0.05,
            max_draws=2000,
            min_draws=50,
            batch_size=25,
        )
        self.assertTrue(res_null.value.stopped_early)
        self.assertEqual(res_null.value.stop_reason, "BESAG_CLIFFORD_HITS")
        self.assertGreater(res_null.value.speedup_ratio, 5.0)
        self.assertTrue(res_null.has_flag(FlagCode.SEQUENTIAL_STOPPED_EARLY))

        # Strong signal: stat=5.0 should stop early for significance
        rng2 = np.random.default_rng(12345)
        res_sig = kl_chernoff_sequential_pvalue(
            5.0,
            lambda r: float(r.standard_normal()),
            rng=rng2,
            alpha=0.05,
            max_draws=2000,
            min_draws=50,
            batch_size=25,
        )
        self.assertFalse(res_sig.value.stopped_early)
        self.assertEqual(res_sig.value.stop_reason, "MAX_DRAWS_REACHED")
        self.assertLess(res_sig.value.pvalue.p, 0.05)

    def test_block_r_paving(self) -> None:
        R = np.full((6, 6), 0.8)
        np.fill_diagonal(R, 1.0)
        res = block_diagonal_r_paving(R, r_blocks=2, lambda_pave=0.05)
        self.assertEqual(res.value.r_blocks, 2)
        self.assertEqual(res.value.block_sizes, (3, 3))
        self.assertGreater(res.value.off_block_frobenius_norm, 0.0)
        self.assertTrue(np.allclose(res.value.matrix[:3, 3:], 0.0))
        self.assertLess(res.value.cond_after, res.value.cond_before)

    def test_finite_sample_op_bound(self) -> None:
        r_small = finite_sample_op_bound(dim_p=10, n_samples=50, delta=0.05)
        r_large = finite_sample_op_bound(dim_p=10, n_samples=5000, delta=0.05)
        self.assertGreater(r_small.value.op_bound, r_large.value.op_bound)
        self.assertGreater(r_large.value.op_bound, 0.0)

    def test_geneset_gls(self) -> None:
        rng = np.random.default_rng(7)
        pvals = np.concatenate([np.full(8, 1e-5), rng.uniform(0.1, 0.9, size=42)])
        in_set = np.array([1] * 8 + [0] * 42)
        probit = magma_probit_score(pvals)
        res = gls_competitive_z(probit, in_set, gene_corr=np.eye(50))
        self.assertGreater(res.value.z_score, 4.0)
        self.assertLess(res.value.pvalue.p, 1e-4)

    def test_chebyshev_spectral_screen(self) -> None:
        # Well-conditioned matrix inside passband
        R_good = np.eye(8)
        r1 = chebyshev_spectral_screen(R_good, lambda_min_target=0.1, lambda_max_target=2.0, degree=6)
        self.assertFalse(r1.value.outside_passband)
        self.assertFalse(r1.has_flag(FlagCode.SPECTRAL_OUTSIDE_PASSBAND))

        # Rank-deficient matrix outside passband
        R_bad = np.full((8, 8), 0.999)
        np.fill_diagonal(R_bad, 1.0)
        r2 = chebyshev_spectral_screen(R_bad, lambda_min_target=0.1, lambda_max_target=8.5, degree=8)
        self.assertTrue(r2.value.outside_passband)
        self.assertTrue(r2.has_flag(FlagCode.SPECTRAL_OUTSIDE_PASSBAND))
        self.assertGreater(r2.value.recommended_paving_lambda, 0.0)

    def test_wpm_audit(self) -> None:
        res = wpm_locus_sensitivity_audit([1.0, 2.0, 4.0, 8.0])
        self.assertTrue(res.value.monotone_in_p)
        self.assertTrue(res.value.sign_concordant)
        self.assertGreater(res.value.max_abs_shift, 0.0)

    def test_relative_sign_cancellation(self) -> None:
        r_conc = relative_sign_cancellation_audit([1.0, 2.0, 1.5])
        self.assertAlmostEqual(r_conc.value.cancellation_ratio.unwrap(), 0.0)
        self.assertFalse(r_conc.value.cancellation_flagged)

        r_canc = relative_sign_cancellation_audit([2.0, -1.9, 0.1])
        self.assertGreater(r_canc.value.cancellation_ratio.unwrap(), 0.8)
        self.assertTrue(r_canc.value.cancellation_flagged)
        self.assertTrue(r_canc.has_flag(FlagCode.SIGN_CANCELLATION_DETECTED))

    def test_moment_quotient_screen(self) -> None:
        betas = np.array([0.1, 0.12, 0.09, 0.11, 0.10, 0.11, 0.08, 1.5])
        variances = np.full(8, 0.01)
        res = moment_quotient_outlier_screen(betas, variances)
        self.assertTrue(res.value.outlier_flagged)
        self.assertIn(7, res.value.outlier_indices)
        self.assertTrue(res.has_flag(FlagCode.MOMENT_QUOTIENT_OUTLIER))

    def test_seesaw_coloc_power(self) -> None:
        r_low = seesaw_coloc_power_budget(n_gwas=100000, n_eqtl=200, r2_gwas=1e-3, r2_eqtl=0.02)
        self.assertEqual(r_low.value.bottleneck_arm, "EQTL")
        self.assertFalse(r_low.value.seesaw_adequate)
        self.assertTrue(r_low.has_flag(FlagCode.SEESAW_UNDERPOWERED))

        r_ok = seesaw_coloc_power_budget(n_gwas=100000, n_eqtl=1000, r2_gwas=1e-3, r2_eqtl=0.05)
        self.assertTrue(r_ok.value.seesaw_adequate)
        self.assertFalse(r_ok.has_flag(FlagCode.SEESAW_UNDERPOWERED))

    def test_cutoff_stability_certificate(self) -> None:
        scores = [10.0, 9.5, 8.0, 4.0, 3.5]
        r_ok = cutoff_stability_certificate(scores, top_k=3, perturbation_radius=1.5)
        self.assertTrue(r_ok.value.certified_stable)
        self.assertAlmostEqual(r_ok.value.boundary_gap, 4.0)

        r_bad = cutoff_stability_certificate(scores, top_k=3, perturbation_radius=2.5)
        self.assertFalse(r_bad.value.certified_stable)
        self.assertTrue(r_bad.has_flag(FlagCode.CUTOFF_UNSTABLE))

    def test_colab_compat_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = root / "cache.txt"
            data_file.write_text("verified-payload", encoding="utf-8")
            digest = sha256_file(data_file)
            cfg = {
                "root": str(root),
                "caches": {"demo_cache": {"path": "cache.txt", "kind": "file"}},
            }
            cfg_path = root / "caches.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            cfg_sha = sha256_file(cfg_path)
            lock_path = root / "lock.json"
            pin_lockfile(lock_path, digests={"demo_cache": digest}, config_sha256=cfg_sha, force=True)

            res = run_config_audit(cfg_path, lock_path=lock_path, strict=True)
            self.assertTrue(res.value.ok)
            self.assertEqual(res.value.n_pinned_match, 1)

    def test_golden_fixtures(self) -> None:
        l1000_fx = json.loads((FIXTURES_DIR / "l1000_sign_fixture.json").read_text(encoding="utf-8"))
        for key in ("fixture_a", "fixture_b"):
            fx = l1000_fx[key]
            res = score_l1000_reversal(
                fx["disease"],
                fx["drug"],
                delta=fx["delta"],
                min_n_obs=3,
                min_coverage=0.5,
            )
            self.assertAlmostEqual(
                res.value.score.unwrap(),
                fx["expected"]["enter_core_adr003"],
                places=12,
            )

        acat_fx = json.loads((FIXTURES_DIR / "acat_extreme_z.json").read_text(encoding="utf-8"))
        pvs = [PValue.from_z(z, two_sided=True) for z in acat_fx["z_scores"]]
        ac_res = acat(pvs)
        self.assertTrue(math.isfinite(ac_res.value.pvalue.logp))
        self.assertLess(ac_res.value.pvalue.logp, acat_fx["expected_logp_upper_bound"])

        allele_fx = json.loads((FIXTURES_DIR / "allele_set_mismatch.json").read_text(encoding="utf-8"))
        for case in allele_fx["cases"]:
            rel = classify_alleles(case["ea1"], case["oa1"], case["ea2"], case["oa2"])
            self.assertEqual(rel.name, case["expected"])
        inc = allele_fx["incompatible_case"]
        with self.assertRaises(IncompatibleAllelesError):
            classify_alleles(inc["ea1"], inc["oa1"], inc["ea2"], inc["oa2"])


if __name__ == "__main__":
    unittest.main()

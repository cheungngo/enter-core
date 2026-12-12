"""Unit tests for enter_core v0.4.0 primitives promoted from Study 086S / 086S-O."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import enter_core
from enter_core import (
    BAR_INCREMENT,
    afr_ld_decoupling_index,
    align_allele_sign,
    calibrated_deattenuated_r,
    compute_hyprcoloc,
    efficacy_gated_pareto_frontier,
    gavish_donoho_effective_rank,
    kriging_ld_eps_op_coupled,
    leave_one_gene_out_jackknife,
    normalized_fragmentation_entropy,
    read_plink_ld_matrix,
    residualize_confounder_signature,
    score_dual_backfire_reversal,
    steiger_dependent_r_test,
)


def _pack_plink_snp(genos: list[int]) -> bytes:
    out_b = bytearray()
    code_map = {2: 0, 1: 2, 0: 3}
    for i in range(0, len(genos), 4):
        byte = 0
        for j in range(4):
            if i + j < len(genos):
                byte |= code_map[genos[i + j]] << (2 * j)
        out_b.append(byte)
    return bytes(out_b)


class TestV040Upgrades(unittest.TestCase):
    def test_version_and_lock(self) -> None:
        self.assertEqual(enter_core.__version__, "0.4.0")
        self.assertEqual(BAR_INCREMENT, 0)

    def test_hyprcoloc_shared_vs_null(self) -> None:
        rng = np.random.default_rng(86040)
        snps = [f"rs{i}" for i in range(40)]
        betas = rng.normal(0.0, 0.02, size=(4, 40))
        betas[:, 9] = [0.42, -0.40, 0.38, 0.36]
        ses = np.full((4, 40), 0.05)
        res = compute_hyprcoloc(betas, ses, snps, ["Per", "Ast", "Mic", "End"])
        self.assertFalse(res.pp_coloc.is_missing)
        self.assertGreater(res.pp_coloc.unwrap(), 0.85)
        self.assertEqual(res.candidate_snp, "rs9")

        bad = compute_hyprcoloc(betas[:1], ses[:1], snps, ["Per"])
        self.assertTrue(bad.pp_coloc.is_missing)

    def test_dual_backfire_and_gated_pareto(self) -> None:
        rng = np.random.default_rng(86041)
        panel = {
            "Haloperidol": {"PPP3CA": -1.5, "PPP1CB": -1.2, "COX8A": -1.0, "CD40": -0.5, "GRIN1": 0.5},
            "Sirolimus": {"PPP3CA": 0.5, "PPP1CB": 0.4, "COX8A": 0.6, "CD40": 2.2, "GRIN1": -2.5},
            "Memantine": {"PPP3CA": 2.0, "PPP1CB": 1.8, "COX8A": 1.6, "CD40": -0.8, "GRIN1": 1.4},
        }
        rows = score_dual_backfire_reversal(
            panel, ["PPP3CA", "PPP1CB", "COX8A"], ["CD40"], ["GRIN1"], n_perm=200, rng=rng
        )
        by_name = {r.compound: r for r in rows}
        self.assertFalse(by_name["Haloperidol"].pareto_optimal)
        self.assertTrue(by_name["Sirolimus"].backfire_flag)
        self.assertFalse(by_name["Sirolimus"].pareto_optimal)
        self.assertTrue(by_name["Memantine"].pareto_optimal)
        self.assertEqual(efficacy_gated_pareto_frontier([-2.0, 2.0], [0.0, 0.0], [-2.0, 2.0], [False, False]), (False, True))

    def test_plink_allele_aligned_ld(self) -> None:
        self.assertEqual(align_allele_sign("A", "G", "A", "G"), 1)
        self.assertEqual(align_allele_sign("G", "A", "A", "G"), -1)
        self.assertEqual(align_allele_sign("T", "C", "A", "G"), 1)
        self.assertEqual(align_allele_sign("A", "C", "A", "G"), 0)

        with tempfile.TemporaryDirectory(prefix="ec_plink_") as td:
            pref = Path(td) / "toy"
            n_s = 24
            Path(f"{pref}.fam").write_text("\n".join(f"F{i} I{i} 0 0 1 -9" for i in range(n_s)) + "\n", encoding="utf-8")
            Path(f"{pref}.bim").write_text("16 rsA 0 100 A G\n16 rsB 0 200 C T\n16 rsC 0 300 G A\n", encoding="utf-8")
            g_a = [2, 2, 1, 0] * 6
            g_b = [0, 0, 1, 2] * 6
            g_c = [2, 0, 2, 0] * 6
            Path(f"{pref}.bed").write_bytes(b"\x6c\x1b\x01" + _pack_plink_snp(g_a) + _pack_plink_snp(g_b) + _pack_plink_snp(g_c))
            raw_out = read_plink_ld_matrix(pref, ["rsA", "rsB", "rsC"])
            self.assertIsNotNone(raw_out.ld_matrix)
            self.assertLess(float(raw_out.ld_matrix[0, 1]), -0.95)

            al_out = read_plink_ld_matrix(pref, ["rsA", "rsB", "rsC"], ea_vec=["A", "T", "G"], nea_vec=["G", "C", "A"])
            self.assertEqual(al_out.align_mode, "ALLELE_EXACT")
            self.assertEqual(al_out.n_flipped, 1)
            self.assertGreater(float(al_out.ld_matrix[0, 1]), 0.95)

    def test_kriging_coupled_and_afr_decoupling(self) -> None:
        R = np.eye(4)
        R[0, 1] = R[1, 0] = 0.90
        z = np.array([5.0, 4.8, 0.2, -3.5])
        out = kriging_ld_eps_op_coupled(R, z, r_thr=0.10)
        self.assertEqual(out.n_coupled, 2)
        self.assertLess(out.eps_op_coupled, out.eps_op_global)

        dec = afr_ld_decoupling_index(0.8595, 0.1653)
        self.assertFalse(dec.is_missing)
        self.assertAlmostEqual(dec.unwrap(), 0.8077, places=3)
        self.assertTrue(afr_ld_decoupling_index(0.01, 0.0).is_missing)

    def test_residualize_logo_steiger(self) -> None:
        rng = np.random.default_rng(86042)
        ap = {f"G{i}": float(rng.normal(0, 1.5)) for i in range(40)}
        ap["MAPK3"] = -0.3
        dz = {g: 0.4 * v + (3.4 if g == "MAPK3" else float(rng.normal(0, 0.2))) for g, v in ap.items()}
        res = residualize_confounder_signature(dz, ap, target_genes=["MAPK3"], n_boot=100, rng=rng)
        self.assertGreater(res.residualized_z["MAPK3"], 2.5)
        self.assertIn("MAPK3", res.target_ci95)
        self.assertGreater(res.target_ci95["MAPK3"][0], 2.0)

        logo = leave_one_gene_out_jackknife(["G1", "G2", "G3", "G4", "G5"], [2.2, 2.5, 2.1, 2.4, 2.3])
        self.assertTrue(logo.polygenic_pass)
        self.assertGreater(logo.worst_logo_stat.unwrap(), 4.0)

        st = steiger_dependent_r_test(0.75, 0.20, 0.30, n=80)
        self.assertFalse(st.z_stat.is_missing or st.p_value.is_missing)
        self.assertLess(st.p_value.unwrap(), 0.001)

    def test_subspace_rank_entropy_calibrated_r(self) -> None:
        rng = np.random.default_rng(86043)
        u = rng.normal(0, 1, size=(30, 1))
        v = rng.normal(0, 1, size=(1, 10))
        X = 5.0 * (u @ v) + rng.normal(0, 0.2, size=(30, 10))
        rk = gavish_donoho_effective_rank(X)
        self.assertEqual(rk.effective_rank, 1)
        self.assertGreater(rk.top_variance_explained, 0.90)
        self.assertFalse(rk.fragmentation_entropy.is_missing)

        ent_eq = normalized_fragmentation_entropy(np.array([1.0, 1.0, 1.0, 1.0]))
        self.assertAlmostEqual(ent_eq.unwrap(), 1.0, places=5)

        cr = calibrated_deattenuated_r(0.5, 0.64, 0.64)
        self.assertAlmostEqual(cr.unwrap(), 0.5 / 0.64, places=4)
        self.assertTrue(calibrated_deattenuated_r(0.5, 0.01, 0.8).is_missing)


if __name__ == "__main__":
    unittest.main()

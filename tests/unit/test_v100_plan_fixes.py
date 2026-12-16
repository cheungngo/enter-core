"""Comprehensive v1.0.0 regression tests covering EC-001 through EC-100."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from enter_core import (
    BAR_INCREMENT,
    AlignmentStatus,
    ColocComputationMode,
    ColocalizationPrior,
    DeattenuationResult,
    EntropyNormalization,
    Flag,
    FlagCode,
    GateOutcome,
    GeneticEvidence,
    GeneticTier,
    Lifted,
    LiftedMatrix,
    LiftedVector,
    MissingReason,
    NumericalStatus,
    PValue,
    Provenance,
    RandomStreamPolicy,
    Result,
    ResultStatus,
    RobustRegressionResult,
    ScientificResult,
    StatisticScale,
    StatisticalScope,
    UncertaintyStatus,
    ValidationStatus,
    align_alleles_detailed,
    calibrated_deattenuated_r,
    calibrated_deattenuated_r_detailed,
    check_capabilities,
    compute_hyprcoloc,
    compute_hyprcoloc_result,
    compute_pairwise_coloc_lifted,
    compute_pairwise_coloc_pph4,
    conditional_prediction_discrepancy,
    dual_cohort_confounder_residualize,
    eligible_signature_pareto_frontier,
    extract_stat_vector,
    format_correlation,
    format_estimate,
    format_interval,
    format_probability,
    gavish_donoho_effective_rank,
    get_capabilities,
    kriging_angular_discrepancy,
    kriging_ld_eps_op_coupled,
    leave_one_gene_out_jackknife,
    named_rng,
    normalized_fragmentation_entropy,
    read_plink_ld_matrix,
    relative_ld_difference,
    residualize_confounder_signature,
    score_dual_signature_reversal,
    solve_linear_system,
    steiger_dependent_r_test,
    stratify_hyprcoloc_tier,
)
from enter_core.claims import REGISTRY
from enter_core.governance.strict_json import dumps_strict
from enter_core.numerics.psd import nearest_correlation_higham


# ---------------------------------------------------------------------------
# EC-001 .. EC-008: HyPrColoc & Pairwise Colocalization
# ---------------------------------------------------------------------------

def test_ec001_ec002_hyprcoloc_missing_uses_typed_flag_and_dict_detail() -> None:
    betas = np.array([[1.0], [2.0]])
    ses = np.array([[0.2], [0.2]])
    res = compute_hyprcoloc_result(betas, ses, snps=["rs1", "rs2"], trait_names=["t1"])
    assert isinstance(res, Result)
    assert res.has_flag(FlagCode.HYPRCOLOC_MISSING)
    assert res.value.pp_coloc.is_missing
    for fl in res.flags:
        assert isinstance(fl.detail, (dict, type(res.provenance.params)))


def test_ec002_flag_detail_rejects_string() -> None:
    with pytest.raises(TypeError):
        Flag(code=FlagCode.HYPRCOLOC_MISSING, detail="invalid_string")  # type: ignore[arg-type]


def test_ec003_ec004_hyprcoloc_k_gt_12_flags_approximate_mode() -> None:
    rng = np.random.default_rng(101)
    k, m = 14, 30
    ses = np.full((k, m), 0.1)
    betas = rng.normal(0.0, 0.1, size=(k, m))
    betas[:, 5] = 0.65
    snps = [f"rs{i}" for i in range(m)]
    traits = [f"trait_{j}" for j in range(k)]
    out = compute_hyprcoloc(betas, ses, snps, traits)
    assert out.computation_mode == ColocComputationMode.REDUCED_SUBSET_MODEL
    assert out.approximation_used is True
    assert not out.pp_coloc.is_missing
    res = compute_hyprcoloc_result(betas, ses, snps, traits)
    assert res.has_flag(FlagCode.HYPRCOLOC_APPROXIMATE)


def test_ec005_pairwise_h3_exact_o_m_matches_o_m2_brute_force() -> None:
    rng = np.random.default_rng(202)
    m = 25
    se1 = np.full(m, 0.1)
    se2 = np.full(m, 0.1)
    beta1 = rng.normal(0.0, 0.25, size=m)
    beta2 = rng.normal(0.0, 0.25, size=m)
    beta1[3] = 0.70
    beta2[11] = 0.65

    p1, p2, p12 = 1e-4, 1e-4, 1e-5
    W = 0.04
    v1, v2 = se1 ** 2, se2 ** 2
    r1 = W / (W + v1)
    r2 = W / (W + v2)
    lbf1 = 0.5 * (np.log(1.0 - r1) + r1 * (beta1 / se1) ** 2)
    lbf2 = 0.5 * (np.log(1.0 - r2) + r2 * (beta2 / se2) ** 2)

    pair_terms = [float(lbf1[i] + lbf2[j]) for i in range(m) for j in range(m) if i != j]
    m_max = max(pair_terms)
    lh3_bf = math.log(p1 * p2) + m_max + math.log(sum(math.exp(t - m_max) for t in pair_terms))

    lbf_sum = lbf1 + lbf2
    lh0 = 0.0
    lh1 = math.log(p1) + float(np.logaddexp.reduce(lbf1))
    lh2 = math.log(p2) + float(np.logaddexp.reduce(lbf2))
    lh4 = math.log(p12) + float(np.logaddexp.reduce(lbf_sum))
    denom = float(np.logaddexp.reduce([lh0, lh1, lh2, lh3_bf, lh4]))
    expected_pph4 = math.exp(lh4 - denom)

    got = compute_pairwise_coloc_pph4(beta1, se1, beta2, se2, p1=p1, p2=p2, p12=p12, prior_var=W)
    assert math.isclose(got, expected_pph4, rel_tol=1e-12, abs_tol=1e-14)


def test_ec006_matched_prior_2_trait_parity() -> None:
    rng = np.random.default_rng(303)
    m = 20
    se1 = np.full(m, 0.1)
    se2 = np.full(m, 0.1)
    beta1 = rng.normal(0.0, 0.1, size=m)
    beta2 = rng.normal(0.0, 0.1, size=m)
    beta1[4] = 0.60
    beta2[4] = 0.58
    prior = ColocalizationPrior(trait_prior=1e-4, shared_prior=1e-5, conditional_prior=None, effect_prior_variance=0.04)
    betas = np.vstack([beta1, beta2])
    ses = np.vstack([se1, se2])
    snps = [f"rs{i}" for i in range(m)]
    hc = compute_hyprcoloc(betas, ses, snps, ["a", "b"], prior=prior)
    pw = compute_pairwise_coloc_lifted(beta1, se1, beta2, se2, p1=1e-4, p2=1e-4, p12=1e-5, prior_var=0.04)
    assert (not hc.pp_coloc.is_missing) and (not pw.is_missing)
    assert math.isclose(hc.pp_coloc.unwrap(), pw.unwrap(), rel_tol=1e-12, abs_tol=1e-13)


def test_ec007_ec008_pairwise_lifted_and_stratification_undetermined() -> None:
    miss = compute_pairwise_coloc_lifted(np.array([]), np.array([]), np.array([]), np.array([]))
    assert miss.is_missing
    assert MissingReason.UNDERPOWERED in miss.reasons

    strat = stratify_hyprcoloc_tier(
        {"only_one": np.array([0.1, 0.2, 0.3])},
        {"only_one": np.array([0.1, 0.1, 0.1])},
        anchor_trait="only_one",
    )
    assert strat.tier == "UNDETERMINED"
    assert strat.joint_pp is None or (isinstance(strat.joint_pp, Lifted) and strat.joint_pp.is_missing) or math.isnan(strat.joint_pp) or strat.joint_pp == 0.0


def test_ec006_invalid_prior_rejected() -> None:
    with pytest.raises(ValueError):
        ColocalizationPrior(trait_prior=0.0, shared_prior=1e-5, conditional_prior=None)
    with pytest.raises(ValueError):
        ColocalizationPrior(trait_prior=1e-4, shared_prior=1e-3, conditional_prior=None)


# ---------------------------------------------------------------------------
# EC-009 .. EC-016: PLINK LD & Kriging Discrepancy
# ---------------------------------------------------------------------------

def _write_synthetic_plink(prefix: Path, geno: np.ndarray, snps: list[tuple[str, int, str, str]]) -> None:
    n_snps, n_samples = geno.shape
    with open(str(prefix) + ".fam", "w", encoding="utf-8") as f:
        for i in range(n_samples):
            f.write(f"FAM{i} IND{i} 0 0 1 -9\n")
    with open(str(prefix) + ".bim", "w", encoding="utf-8") as f:
        for rsid, pos, a1, a2 in snps:
            f.write(f"1\t{rsid}\t0\t{pos}\t{a1}\t{a2}\n")
    code_map = {0: 0b00, -1: 0b01, 1: 0b10, 2: 0b11}
    n_bytes = (n_samples + 3) // 4
    buf = bytearray([0x6C, 0x1B, 0x01])
    for s in range(n_snps):
        for b in range(n_bytes):
            byte = 0
            for k in range(4):
                idx = 4 * b + k
                val = int(geno[s, idx]) if idx < n_samples else 0
                byte |= (code_map[val] << (2 * k))
            buf.append(byte)
    Path(str(prefix) + ".bed").write_bytes(bytes(buf))


def test_ec009_ec011_ec013_ec014_ec015_plink_compact_ld_and_guards() -> None:
    rng = np.random.default_rng(404)
    n_samples = 40
    g0 = rng.binomial(2, 0.3, size=n_samples)
    g1 = g0.copy()
    g1[:4] = 2 - g1[:4]
    g2 = rng.binomial(2, 0.45, size=n_samples)
    g3 = rng.binomial(2, 0.4, size=n_samples)
    g3[:10] = -1  # call rate 0.75 < 0.90

    with tempfile.TemporaryDirectory() as td:
        prefix = Path(td) / "panel"
        _write_synthetic_plink(
            prefix,
            np.vstack([g0, g1, g2, g3]),
            [("rs1", 100, "A", "G"), ("rs2", 200, "C", "T"), ("rs3", 250, "A", "C"), ("rs4", 300, "G", "A")],
        )
        out = read_plink_ld_matrix(
            str(prefix),
            ["rs1", "rs2", "rs3", "rs4", "rs_absent"],
            ea_vec=["A", "T", "A", "G", "A"],
            nea_vec=["G", "C", "C", "A", "T"],
            min_call_rate=0.90,
            regularize=False,
        )
        # EC-009: compact 3x3 LD matrix only for retained variants (NOT 5x5 identity-padded)
        assert out.ld_matrix is not None
        assert out.ld_matrix.shape == (3, 3)
        assert out.retained_rsids == ("rs1", "rs2", "rs3")
        # EC-011: raw LD is unregularized unless opted in
        assert out.raw_ld_matrix is not None
        assert np.allclose(out.ld_matrix, out.raw_ld_matrix)
        assert out.conditioning is not None
        assert out.conditioning.regularization_applied is False
        # Sign flip on rs2 (T/C vs C/T) flips correlation sign
        assert out.ld_matrix[0, 1] < 0.0

        # EC-012: missing file -> mean_missing_rate is None, Lifted is missing
        bad = read_plink_ld_matrix(str(Path(td) / "nonexistent"), ["rs1"], ea_vec=["A"], nea_vec=["G"])
        assert bad.ld_matrix is None
        assert bad.mean_missing_rate is None
        assert bad.mean_missing_rate_lifted.is_missing

        # EC-014: duplicate variant in BIM rejected by default
        dup_prefix = Path(td) / "dup_panel"
        _write_synthetic_plink(
            dup_prefix,
            np.vstack([g0, g1]),
            [("rs1", 100, "A", "G"), ("rs1", 100, "A", "G")],
        )
        dup_out = read_plink_ld_matrix(str(dup_prefix), ["rs1"], ea_vec=["A"], nea_vec=["G"])
        assert dup_out.ld_matrix is None
        assert len(dup_out.retained_rsids) == 0 and "DUPLICATE" in dup_out.align_mode


def test_ec015_align_alleles_detailed_detects_incomplete_metadata() -> None:
    sign, st = align_alleles_detailed("A", "", "A", "G")
    assert st == AlignmentStatus.MISSING_ALLELE
    assert sign == 0
    sign2, st2 = align_alleles_detailed("A", "T", "A", "T")
    assert st2 == AlignmentStatus.PALINDROMIC_UNRESOLVED
    assert sign2 == 0


def test_ec016_kriging_angular_discrepancy_and_relative_ld_diff() -> None:
    R = np.array([[1.0, 0.8, 0.05], [0.8, 1.0, 0.05], [0.05, 0.05, 1.0]])
    z = np.array([3.5, 3.1, -0.2])
    out = kriging_angular_discrepancy(R, z)
    out_alias = kriging_ld_eps_op_coupled(R, z)
    assert math.isclose(out.eps_op_coupled, out_alias.eps_op_coupled, abs_tol=1e-15)
    assert out.n_coupled == 2
    assert out.eps_op_coupled < 0.1
    assert conditional_prediction_discrepancy is kriging_angular_discrepancy

    assert math.isclose(relative_ld_difference(0.8, 0.2).unwrap(), 0.75)
    assert relative_ld_difference(1.5, 0.2).is_missing
    assert relative_ld_difference(0.05, 0.02, min_reference_r2=0.1).is_missing


# ---------------------------------------------------------------------------
# EC-017 .. EC-024: Residualization, LOGO Jackknife, Steiger, Scale Guard
# ---------------------------------------------------------------------------

def test_ec017_ec018_huber_irls_sqrt_w_matches_estimating_equation() -> None:
    rng = np.random.default_rng(505)
    n = 80
    x = rng.normal(0.0, 1.0, size=n)
    y = 0.5 + 1.8 * x + rng.normal(0.0, 0.25, size=n)
    y[0] += 18.0
    y[1] -= 15.0
    z_map = {f"g{i}": float(y[i]) for i in range(n)}
    c_map = {f"g{i}": float(x[i]) for i in range(n)}

    res = residualize_confounder_signature(z_map, c_map, robust=True, n_boot=50, rng=np.random.default_rng(1))
    assert res.fit is not None
    rr = res.fit
    assert isinstance(rr, RobustRegressionResult)
    assert rr.converged is True
    resid = y - (rr.coefficients[0] + rr.coefficients[1] * x)
    delta = 1.345 * rr.scale.unwrap()
    abs_r = np.abs(resid)
    w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
    assert abs(float(np.sum(w * resid))) < 1e-5
    assert abs(float(np.sum(w * resid * x))) < 1e-5


def test_ec019_residualize_excludes_unadjusted_genes_and_dual_cohort_works() -> None:
    z = {"g1": 2.0, "g2": -1.5, "g3": 3.0, "g4": -2.5, "g5": 1.2, "g6": -0.8, "g_unadj": 9.9}
    c = {"g1": 1.0, "g2": -1.0, "g3": 1.5, "g4": -1.2, "g5": 0.5, "g6": -0.3}
    res = residualize_confounder_signature(z, c, n_boot=30, rng=np.random.default_rng(2))
    assert "g_unadj" not in res.residualized_z
    assert "g_unadj" in res.unadjusted_genes
    assert set(res.residualized_z.keys()) == set(c.keys())

    z_b = {"g1": 1.8, "g2": -1.3, "g3": 2.7, "g4": -2.1, "g5": 1.1, "g6": -0.6}
    dual = dual_cohort_confounder_residualize(
        target_by_gene=z,
        confounder_by_gene=c,
        cohort_maps={"cohort_a": z, "cohort_b": z_b},
        rng=np.random.default_rng(3),
    )
    assert dual["cohort_a"] is not None
    assert dual["cohort_b"] is not None
    assert dual["cohort_a"].n_shared == 6


def test_ec021_ec022_logo_jackknife_sign_reversal_counterexample() -> None:
    genes = ["g0", "g1", "g2"]
    z_a = [13.0, -4.0, -5.0]
    out = leave_one_gene_out_jackknife(genes, z_a)
    assert out.full_stat.unwrap() > 0.0
    assert out.all_signs_consistent.unwrap() is False
    assert out.n_sign_reversals >= 1
    assert out.top_driver_gene in ("g0", "g1")

    small = leave_one_gene_out_jackknife(["a", "b"], [1.0, 2.0])
    assert small.stability_outcome == GateOutcome.UNDETERMINED


def test_ec023_steiger_rejects_non_psd_correlation_triple() -> None:
    out = steiger_dependent_r_test(0.9, 0.9, -0.9, n=100)
    assert out.joint_determinant.unwrap() <= 0.0
    assert out.z_stat.is_missing
    assert out.p_value.is_missing
    assert MissingReason.INVALID_CORRELATION in out.z_stat.reasons


def test_ec024_extract_stat_vector_rejects_scale_mixing() -> None:
    rows = [
        {"gene": "G1", "Z": 2.5},
        {"gene": "G2", "beta": 0.4},
    ]
    with pytest.raises(ValueError, match="[Ss]cale"):
        extract_stat_vector(rows, strict_single_scale=True)


# ---------------------------------------------------------------------------
# EC-025 .. EC-028: Cross-Ancestry Subspace & Deattenuation
# ---------------------------------------------------------------------------

def test_ec025_ec026_ec027_subspace_rank_entropy_deattenuation() -> None:
    empty_out = gavish_donoho_effective_rank(np.zeros((1, 1)))
    assert empty_out.status == "INVALID_INPUT"
    assert empty_out.effective_rank_lifted.is_missing

    sv = np.array([1.0, 1.0, 0.0, 0.0])
    h_full = normalized_fragmentation_entropy(sv, normalization=EntropyNormalization.FULL_DIMENSION)
    h_pos = normalized_fragmentation_entropy(sv, normalization=EntropyNormalization.POSITIVE_SUPPORT)
    assert math.isclose(h_full.unwrap(), 0.5, abs_tol=1e-12)
    assert math.isclose(h_pos.unwrap(), 1.0, abs_tol=1e-12)
    neg = normalized_fragmentation_entropy(np.array([1.0, -0.2]))
    assert neg.is_missing and MissingReason.INVALID_INPUT in neg.reasons

    det = calibrated_deattenuated_r_detailed(0.8, 0.5, 0.5)
    assert isinstance(det, DeattenuationResult)
    assert math.isclose(det.corrected_r_raw.unwrap(), 1.6, abs_tol=1e-12)
    assert math.isclose(det.corrected_r_bounded.unwrap(), 1.0, abs_tol=1e-12)
    assert det.boundary_exceeded is True
    assert math.isclose(calibrated_deattenuated_r(0.8, 0.5, 0.5).unwrap(), 1.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# EC-029 .. EC-032 + Layer 0/1/Capabilities/Perturbation/CLI
# ---------------------------------------------------------------------------

def test_ec030_deep_immutability_and_idempotent_transitive_upstream() -> None:
    bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    r1 = nearest_correlation_higham(bad)
    with pytest.raises(TypeError):
        r1.provenance.params["tamper"] = 1  # type: ignore[index]

    r2 = Result(
        value={"x": [1, 2, 3]},
        flags=(),
        provenance=Provenance(claim_id="TEST.R2", function="test.r2", params={"k": 1}),
        schema="test.v1",
    )
    with pytest.raises(TypeError):
        r2.value["x"] = 999  # type: ignore[index]

    c1 = r2.with_upstream(r1)
    c2 = c1.with_upstream(r1)
    assert c1.flags == c2.flags
    assert c1.scientific_digest() == c2.scientific_digest()


def test_layer0_v2_scientific_result_genetic_evidence_and_named_rng() -> None:
    sr = ScientificResult(
        value=Lifted.of(0.42),
        method_id="TEST.METHOD",
        method_version="1.0.0",
        schema_version="2.0",
        result_status=ResultStatus.COMPLETED,
        statistical_scope=StatisticalScope.ASSOCIATION,
        numerical_status=NumericalStatus.STABLE,
        uncertainty_status=UncertaintyStatus.INFERENCE_AVAILABLE,
        flags=(),
        provenance=Provenance(claim_id="TEST.METHOD", function="test.method", params={}),
        validation_profile=ValidationStatus.REFERENCE_VERIFIED,
    )
    assert BAR_INCREMENT == 0
    assert sr.to_dict()['schema_version'] == '2.0'

    ge = GeneticEvidence(
        association=GateOutcome.PASSED,
        fine_mapping=GateOutcome.PASSED,
        colocalization=GateOutcome.PASSED,
        replication=GateOutcome.PASSED,
        domain_compatibility=GateOutcome.PASSED,
        statistical_validity=GateOutcome.PASSED,
        provenance=Provenance(claim_id="COLOC.GATE", function="test.ge", params={}),
    )
    assert ge.project_tier() in (GeneticTier.H2_FINEMAPPED, GeneticTier.H2_COLOC_CRITERIA_MET)
    rt = GeneticEvidence.from_dict(ge.to_dict())
    assert rt.project_tier() == ge.project_tier()

    a1 = named_rng(2026, analysis_id="demo", method_id="bootstrap", hypothesis_id="locus_1").normal(size=5)
    b1 = named_rng(2026, analysis_id="demo", method_id="permutation", hypothesis_id="locus_2").normal(size=5)
    b2 = named_rng(2026, analysis_id="demo", method_id="permutation", hypothesis_id="locus_2").normal(size=5)
    a2 = named_rng(2026, analysis_id="demo", method_id="bootstrap", hypothesis_id="locus_1").normal(size=5)
    assert np.array_equal(a1, a2)
    assert np.array_equal(b1, b2)


def test_lifted_vector_and_matrix_immutable_and_strict_json() -> None:
    lv = LiftedVector(
        ids=("rs1", "rs2"),
        values=np.array([1.5, 0.0]),
        observed_mask=np.array([True, False]),
        missing_reasons=(None, MissingReason.VARIANT_NOT_FOUND),
        scale=StatisticScale.Z_SCORE,
    )
    assert lv.n_observed == 1
    assert bool(lv.observed_mask[0]) is True and bool(lv.observed_mask[1]) is False
    with pytest.raises(ValueError):
        lv.values[0] = 99.0

    lm = LiftedMatrix(
        row_ids=("rs1", "rs2"),
        col_ids=("rs1", "rs2"),
        values=np.eye(2),
        observed_mask=np.ones((2, 2), dtype=bool),
    )
    parsed = json.loads(dumps_strict({"v": lv, "m": lm}))
    assert parsed["v"]["ids"] == ["rs1", "rs2"]
    assert parsed["m"]["row_ids"] == ["rs1", "rs2"]


def test_layer1_capabilities_policy_solvers_and_formatters() -> None:
    caps = get_capabilities()
    assert caps.sis_version == "2.0"
    assert caps.version == "2.0.0"
    ok, missing = check_capabilities(["coloc.hyprcoloc.v2"])
    assert ok is True and missing == ()
    ok2, missing2 = check_capabilities(["NONEXISTENT.METHOD"])
    assert ok2 is False and "NONEXISTENT.METHOD" in missing2

    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    sol = solve_linear_system(A, b, symmetric_pd=True)
    assert sol.solver == "cholesky"
    assert sol.backward_error.unwrap() < 1e-14
    assert np.allclose(A @ sol.solution, b)

    assert format_estimate(1.23456) == "1.2346"
    assert format_estimate(Lifted.missing(MissingReason.NOT_EVALUATED)) == "MISSING(NOT_EVALUATED)"
    assert format_probability(1e-8) == "1.000e-08"
    assert format_correlation(0.51234) == "0.5123"
    assert format_interval(0.1, 0.9) == "[0.1000, 0.9000]"


def test_perturbation_non_clinical_scope_and_aliases() -> None:
    panel = {
        "drug_a": {
            "G1": -2.5, "G2": -2.0, "G3": -1.8, "G4": -1.5,
            "I1": -0.5, "I2": -0.2, "L1": 0.8, "L2": 0.5,
            "B1": 0.1, "B2": -0.1, "B3": 0.2, "B4": -0.2,
        }
    }
    rows = score_dual_signature_reversal(
        panel,
        target_up_genes=["G1", "G2", "G3", "G4"],
        inflam_backfire_genes=["I1", "I2"],
        ltp_guard_genes=["L1", "L2"],
        n_perm=20,
        rng=np.random.default_rng(7),
    )
    assert len(rows) == 1
    r = rows[0]
    assert r.analysis_scope == "COMPUTATIONAL_SIGNATURE"
    assert r.clinical_efficacy_established is False
    assert r.clinical_safety_established is False
    assert r.bar_increment == 0
    front = eligible_signature_pareto_frontier([r.efficacy_restore_z.unwrap()], [r.total_backfire_penalty], [r.net_guarded_score.unwrap()], [r.backfire_flag])
    assert isinstance(front, (list, tuple))


def test_ec029_ec032_claims_json_and_cli_commands() -> None:
    errors, stats = REGISTRY.collect_evidence()
    assert errors == []
    assert stats["n_missing"] == 0
    assert len(REGISTRY.registry_digest()) == 64

    for args in (
        ["version"],
        ["capabilities"],
        ["doctor"],
        ["claims", "validate"],
        ["claims", "collect"],
        ["claims", "report"],
        ["release", "readiness"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "enter_core.cli.main", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI {args} failed: {proc.stderr}\n{proc.stdout}"

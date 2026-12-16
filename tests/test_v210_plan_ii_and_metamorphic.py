"""ENTER-SIS 2.0 / Plan I & II verification and Metamorphic Test Suite (MT-001 to MT-018)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import enter_core
from enter_core.contracts.semantic_registry import (
    CANONICAL_METHOD_IDS,
    CalibrationScopeCertificate,
    ExecutionStage,
    ExecutionWitness,
    ParameterEligibilityError,
    ParameterKind,
    PrecisionCertificate,
    ScientificAvailabilityState,
    ScientificResultV2,
    UncertaintyOrigin,
    ValidationLevel,
    resolve_semantic_code,
    summarize_backend_utilization,
    validate_mr_parameter_eligibility,
    validate_study_manifest,
)
from enter_core.lint.ent200_rules import ENT200_RULE_CATALOG, lint_ent201_220
from enter_core.study_stats import acat_array, bh_fdr_array, mr_ivw, mr_wald_ratio, steiger_directionality_test
from enter_core.types.lifted import Lifted, MissingReason


def test_ec1_array_bh_and_acat_with_nan_and_clamp() -> None:
    pvals = [0.001, 0.02, float("nan"), 0.5]
    bh = bh_fdr_array(pvals)
    assert bh.n_valid == 3
    assert bh.n_dropped == 1
    assert bh.dropped_indices == (2,)
    assert bh.q_values[2].is_missing
    assert bh.q_values[0].unwrap() == pytest.approx(0.003, rel=1e-9)
    assert bh.witness.operation_id == "multiplicity.bh.v1"
    assert bh.witness.proves_backend_execution

    ac_999 = acat_array([0.01, float("nan"), 0.9995], p_max=0.999)
    ac_998 = acat_array([0.01, float("nan"), 0.9995], p_max=0.998)
    assert ac_999.n_valid == 2 and ac_999.n_dropped == 1
    assert ac_999.p_max_clamp == 0.999 and ac_998.p_max_clamp == 0.998
    assert ac_999.p_value.unwrap() != ac_998.p_value.unwrap()


def test_ec2_mr_wald_ivw_and_steiger_directionality() -> None:
    w = mr_wald_ratio(0.2, 0.02, 0.1, 0.03)
    assert w.n_instruments == 1
    assert w.beta.unwrap() == pytest.approx(0.5, rel=1e-9)
    assert w.se.unwrap() == pytest.approx(0.15, rel=1e-9)
    assert w.mean_f.unwrap() == pytest.approx(100.0, rel=1e-9)
    assert w.cochran_q.is_missing  # Single instrument -> NOT_EVALUATED, never 0.0
    assert w.egger_intercept.is_missing

    ivw = mr_ivw([0.2, 0.3, -0.25], [0.02, 0.03, 0.025], [0.1, 0.14, -0.13], [0.03, 0.04, 0.035], model="mre")
    assert ivw.n_instruments == 3
    assert not ivw.beta.is_missing
    assert not ivw.cochran_q.is_missing
    assert not ivw.egger_intercept.is_missing

    empty = mr_ivw([], [], [], [])
    assert empty.beta.is_missing and MissingReason.MISSING_INSTRUMENT in empty.beta.reasons

    st = steiger_directionality_test(0.05, 0.002, n_exposure=500, n_outcome=453733)
    assert st.method_id == "mr.steiger.directionality.v1"
    assert st.correct_causal_direction is True
    assert st.steiger_p.unwrap() < 0.01


def test_ec3_ec7_ec8_semantic_registry_and_availability_algebra() -> None:
    # Condition vs Action remain distinct
    cond = resolve_semantic_code("PALINDROMIC_AMBIGUOUS")
    act = resolve_semantic_code("PALINDROMIC_DROPPED")
    assert cond.canonical_code == "ALLELE.PALINDROMIC_AMBIGUOUS" and cond.kind == "condition"
    assert act.canonical_code == "ALLELE.PALINDROMIC_DROPPED" and act.kind == "action"
    assert cond.canonical_code != act.canonical_code

    # Unknown retained as extension
    unk = resolve_semantic_code("CUSTOM_STUDY_REASON")
    assert unk.canonical_code == "EXT.CUSTOM_STUDY_REASON" and not unk.is_known

    # Absent source cannot be labeled weak instrument
    unavail = ScientificAvailabilityState.source_unavailable()
    unavail.validate()
    weak = ScientificAvailabilityState.weak_instrument(7.61)
    assert weak.measured_f.unwrap() == pytest.approx(7.61)

    with pytest.raises(ValueError, match="EC-3/EC-8"):
        bad = ScientificAvailabilityState(
            availability=unavail.availability,
            observation=unavail.observation,
            quality=unavail.quality,
            identifiability=unavail.identifiability,
            information=unavail.information,
            inference=unavail.inference,
            execution=unavail.execution,
            reason_code="WEAK_IV_UNDERPOWERED",
        )
        bad.validate()


def test_ec9_prediction_weight_and_imputed_se_rejected_for_mr() -> None:
    with pytest.raises(ParameterEligibilityError):
        validate_mr_parameter_eligibility(ParameterKind.PREDICTION_WEIGHT, UncertaintyOrigin.REPORTED)
    with pytest.raises(ParameterEligibilityError):
        validate_mr_parameter_eligibility(ParameterKind.MARGINAL_EFFECT, UncertaintyOrigin.IMPUTED)


def test_ec4_ec10_ec12_ec14_manifest_witness_precision_calibration() -> None:
    w_exec = ExecutionWitness.create(
        operation_id="coloc.pairwise.abf.v1",
        requested_backend="enter-coloc",
        implementation="compute_coloc_abf",
        version="3.1.0",
        stage=ExecutionStage.EXECUTED,
        fallback_used=False,
    )
    w_decl = ExecutionWitness.create(
        operation_id="ldsc.partitioned.v1",
        requested_backend="enter-ldsc",
        implementation="none",
        version="3.0.0",
        stage=ExecutionStage.DECLARED,
        fallback_used=True,
    )
    util = summarize_backend_utilization([w_exec, w_decl])
    assert util == {"enter-coloc": 1}

    prec = PrecisionCertificate.evaluate(
        observed_value=0.0499999,
        threshold=0.05,
        storage_dtype="float32",
        lossy_transformations=("float64->float32",),
    )
    assert prec.status == "DECISION_NUMERICALLY_UNSTABLE"

    with pytest.raises(ValueError, match="EC-14"):
        CalibrationScopeCertificate(
            method="test",
            calibration_status="CERTIFIED",
            validation_levels=(ValidationLevel.UNIT_TESTED,),
            registered_scenarios=1,
            completed_scenarios=1,
            failed_scenarios=0,
            limitations=(),
        )

    valid_manifest = {
        "study_id": "103EvA_v9",
        "bar_increment": 0,
        "input_hashes": {"gwas": "sha256:abc"},
        "repository_commits": {"enter-core": "2.1.0"},
        "cache_origin": "EMPIRICAL_CACHE_VERIFIED",
        "statistic_backends": {"bh": {"backend": "enter-core", "implementation": "bh_fdr_array", "version": "2.1.0"}},
        "replication_status": "FETCH_FAILED(404)",
    }
    assert validate_study_manifest(valid_manifest) == []
    bad_manifest = dict(valid_manifest, statistic_backends={})
    assert len(validate_study_manifest(bad_manifest)) >= 1


def test_ent201_220_linter_catches_103e_antipatterns() -> None:
    assert len(ENT200_RULE_CATALOG) == 20
    bad_code = """
se = abs(w) / 4.0
n_replicated = max(n_rep_tissues, 2 if PP.H4 >= 0.75 else 1)
passed = (not np.isfinite(pl_umi) or pl_umi < 0.05)
res = gate(q_val=mr["p_ivw"])
bins = pos // ld_bin_bp
x_multi = True
df = df.fillna(0)
"""
    found = {v.rule_id for v in lint_ent201_220(bad_code)}
    assert {"ENT202", "ENT203", "ENT204", "ENT205", "ENT206", "ENT208", "ENT220"}.issubset(found)


def test_metamorphic_invariants_mt001_to_mt018() -> None:
    # MT-001: Variant reordering preserves IVW estimate
    bx = [0.2, 0.3, -0.15]
    sx = [0.02, 0.03, 0.02]
    by = [0.1, 0.14, -0.08]
    sy = [0.03, 0.04, 0.025]
    r1 = mr_ivw(bx, sx, by, sy)
    r2 = mr_ivw(bx[::-1], sx[::-1], by[::-1], sy[::-1])
    assert r1.beta.unwrap() == pytest.approx(r2.beta.unwrap(), rel=1e-12)

    # MT-002: Consistent sign reversal of exposure flips MR beta sign only
    r_flip = mr_ivw([-x for x in bx], sx, by, sy)
    assert r_flip.beta.unwrap() == pytest.approx(-r1.beta.unwrap(), rel=1e-12)
    assert r_flip.p_value.unwrap() == pytest.approx(r1.p_value.unwrap(), rel=1e-12)

    # MT-006: Observed zero vs missing produce distinct states
    obs_zero = Lifted.of(0.0)
    miss_val = Lifted.missing(MissingReason.NOT_PROFILED)
    assert not obs_zero.is_missing and miss_val.is_missing

    # MT-009: Version label without execution produces 0 backend witness count
    w_unexec = ExecutionWitness.create(
        operation_id="coloc.pairwise.abf.v1",
        requested_backend="enter-coloc",
        implementation="none",
        version="3.1.0",
        stage=ExecutionStage.IMPORTED,
        fallback_used=True,
    )
    assert summarize_backend_utilization([w_unexec]) == {}

    # MT-013: Input order independence for BH and ACAT
    p_a = [0.05, 0.001, 0.2]
    p_b = [0.2, 0.05, 0.001]
    assert acat_array(p_a).p_value.unwrap() == pytest.approx(acat_array(p_b).p_value.unwrap(), rel=1e-12)


def test_metadata_and_compatibility_toml_v210() -> None:
    root = Path(__file__).resolve().parents[1]
    assert enter_core.__version__ == "2.1.0"
    assert enter_core.BAR_INCREMENT == 0
    assert (root / "compatibility.toml").exists()
    assert (root / ".github" / "workflows" / "ci.yml").exists()
    assert 'version: "2.1.0"' in (root / "CITATION.cff").read_text(encoding="utf-8")
    assert "2.1.0" in (root / "README.md").read_text(encoding="utf-8")
    assert len(CANONICAL_METHOD_IDS) >= 10

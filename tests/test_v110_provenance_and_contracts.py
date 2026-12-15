"""Tests for enter-core v1.1.0 scientific contracts, provenance, registries, cache, gates, and SIS rules."""

from __future__ import annotations

import numpy as np
import pytest

from enter_core._version import __missingness_schema_version__, __sis_version__, __version__
from enter_core.capabilities import (
    BackendExecutionRecord,
    CapabilityNegotiationError,
    get_capabilities,
    require_capability,
)
from enter_core.governance.cache import (
    CacheVerificationState,
    compute_cache_key,
    verify_cache_entry,
)
from enter_core.governance.gates import (
    EvidenceAxisState,
    EvidenceStateVector,
    GateStatus,
    StudyFinding,
    evaluate_five_gates,
    reconcile_studies,
)
from enter_core.lint.sis_rules import SIS_RULE_CATALOG, lint_sis_rules
from enter_core.provenance import (
    EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE,
    SCIENTIFIC_SUCCESS_DOES_NOT_REQUIRE_POSITIVE_FINDINGS,
    SILENT_SCIENTIFIC_BACKEND_SUBSTITUTION,
    SYNTHETIC_MEASUREMENTS_IN_EMPIRICAL_RESULTS,
    EvidenceLineage,
    EvidenceOrigin,
    ExecutionMode,
    ExecutionPolicyViolation,
    check_execution_allowed,
    is_empirical_promotable,
    propagate_origin,
)
from enter_core.registry import (
    composition_sha256,
    diff_registries,
    freeze_registry,
    validate_registry,
)
from enter_core.types.lifted import Lifted, MissingReason
from enter_core.types.quantities import (
    EffectAlleleFrequency,
    EffectEstimate,
    GenotypeCovariance,
    MinorAlleleFrequency,
    PosteriorInclusionProbability,
    PosteriorProbability,
    PValue,
    SignedLDMatrix,
    SquaredLDMatrix,
    StandardError,
    ZScore,
)


def test_version_and_standing_invariants() -> None:
    assert __version__ == "1.1.0"
    assert __sis_version__ == "1.1"
    assert __missingness_schema_version__ == "1.1"
    assert EMPIRICAL_PROMOTION_REQUIRES_EMPIRICAL_LINEAGE is True
    assert SYNTHETIC_MEASUREMENTS_IN_EMPIRICAL_RESULTS == "FORBIDDEN"
    assert SILENT_SCIENTIFIC_BACKEND_SUBSTITUTION == "FORBIDDEN"
    assert SCIENTIFIC_SUCCESS_DOES_NOT_REQUIRE_POSITIVE_FINDINGS is True


def test_transitive_origin_propagation_and_execution_modes() -> None:
    # Pure empirical -> EMPIRICAL_DERIVED
    assert propagate_origin(EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.EMPIRICAL_CACHE_VERIFIED) == EvidenceOrigin.EMPIRICAL_DERIVED
    # Empirical + simulated -> HYBRID (non-promotable)
    hybrid = propagate_origin(EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.SIMULATED)
    assert hybrid == EvidenceOrigin.HYBRID
    assert not is_empirical_promotable(hybrid)
    # Empirical + benchmark -> HYBRID (non-promotable)
    assert propagate_origin(EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.CURATED_BENCHMARK) == EvidenceOrigin.HYBRID
    # Empirical + unknown -> UNKNOWN
    assert propagate_origin(EvidenceOrigin.EMPIRICAL_RAW, EvidenceOrigin.UNKNOWN) == EvidenceOrigin.UNKNOWN

    # ExecutionMode enforcement (E097-01)
    assert check_execution_allowed(ExecutionMode.EMPIRICAL_STRICT, EvidenceOrigin.EMPIRICAL_RAW, for_promotion=True)
    with pytest.raises(ExecutionPolicyViolation):
        check_execution_allowed(ExecutionMode.EMPIRICAL_STRICT, EvidenceOrigin.SIMULATED, for_promotion=True)
    with pytest.raises(ExecutionPolicyViolation):
        check_execution_allowed(ExecutionMode.EMPIRICAL_STRICT, EvidenceOrigin.CURATED_BENCHMARK)
    # Exploratory allows empirical inputs, forbids empirical certification
    assert check_execution_allowed(ExecutionMode.EMPIRICAL_EXPLORATORY, EvidenceOrigin.EMPIRICAL_RAW, for_promotion=False)
    with pytest.raises(ExecutionPolicyViolation):
        check_execution_allowed(ExecutionMode.EMPIRICAL_EXPLORATORY, EvidenceOrigin.EMPIRICAL_RAW, for_promotion=True)

    # Lineage combination
    l1 = EvidenceLineage(origin=EvidenceOrigin.EMPIRICAL_RAW, source_ids=("gwas_scz",))
    l2 = EvidenceLineage(origin=EvidenceOrigin.SIMULATED, source_ids=("sim_ld",))
    merged = l1.combine([l2], method_id="susie_rss")
    assert merged.origin == EvidenceOrigin.HYBRID
    assert not merged.empirical_promotable
    assert "NON_EMPIRICAL_LINEAGE" in merged.flags


def test_missingness_contract_and_no_bool() -> None:
    m = Lifted.missing(MissingReason.NO_CREDIBLE_SET)
    with pytest.raises(TypeError):
        bool(m)
    d = m.to_contract_dict(origin="EMPIRICAL_DERIVED", method="susie_rss")
    assert d == {
        "state": "MISSING",
        "reason": "NO_CREDIBLE_SET",
        "value": None,
        "origin": "EMPIRICAL_DERIVED",
        "method": "susie_rss",
    }


def test_typed_quantities_reject_silent_substitutions() -> None:
    z = ZScore(4.2)
    with pytest.raises(TypeError):
        EffectEstimate.from_z_standardized(z)
    b = EffectEstimate.from_z_standardized(z, declared_standardized=True)
    assert b.value == 4.2 and b.unit == "standardized_z"

    with pytest.raises(ValueError):
        StandardError(0.0)
    with pytest.raises(ValueError):
        MinorAlleleFrequency(0.65)
    assert EffectAlleleFrequency(0.80).value == 0.80
    assert PosteriorProbability(0.98, hypothesis="H4").value == 0.98
    assert PosteriorInclusionProbability(0.91).value == 0.91
    assert abs(float(np.exp(PValue.from_p(0.01).logp)) - 0.01) < 1e-12

    # E097-11: SignedLDMatrix preserves negative r; SquaredLDMatrix refuses sqrt(r^2) conversion
    R = np.array([[1.0, -0.8], [-0.8, 1.0]])
    s_ld = SignedLDMatrix(values=R, variant_ids=("rs1", "rs2"))
    assert s_ld.values[0, 1] == -0.8
    r2_ld = SquaredLDMatrix(values=R ** 2, variant_ids=("rs1", "rs2"))
    with pytest.raises(TypeError):
        r2_ld.to_signed()

    cov = GenotypeCovariance(values=np.array([[0.25, 0.1], [0.1, 0.36]]), variant_ids=("rs1", "rs2"))
    np.testing.assert_allclose(cov.genotype_sds, [0.5, 0.6])


def test_registry_and_cache_integrity() -> None:
    # E097-14: Changed frozen gene values -> registry mismatch + sign flip detected
    r_ab = freeze_registry("097DvB_anchors", "1.0.0", {"SLC39A13": {"LDL_Z": -4.65, "HDL_Z": -47.83}})
    r_c = freeze_registry("097DvB_anchors", "1.0.1", {"SLC39A13": {"LDL_Z": -17.34, "HDL_Z": 9.88}})
    ok, errs = validate_registry(r_ab)
    assert ok and not errs
    diff = diff_registries(r_ab, r_c)
    assert not diff.identical
    assert "SLC39A13.HDL_Z" in diff.sign_flips
    assert composition_sha256(["sarcosine", "sulforaphane"]) != composition_sha256(["sarcosine", "metformin"])

    # E097-13: Same SNP count, different order -> CACHE_REJECTED_ORDER_CHANGED
    _, m1 = compute_cache_key(
        input_data_digest="a", ordered_variant_ids=["rs1", "rs2", "rs3"],
        allele_orientation_digest="b", ld_matrix_digest="c",
        numerical_policy_digest="d", method_version="2.1.0",
        software_environment_digest="e", scientific_design_digest="f",
    )
    _, m2 = compute_cache_key(
        input_data_digest="a", ordered_variant_ids=["rs1", "rs3", "rs2"],
        allele_orientation_digest="b", ld_matrix_digest="c",
        numerical_policy_digest="d", method_version="2.1.0",
        software_environment_digest="e", scientific_design_digest="f",
    )
    assert verify_cache_entry(m1, m1) == CacheVerificationState.CACHE_HIT_EXACT
    assert verify_cache_entry(m1, m2) == CacheVerificationState.CACHE_REJECTED_ORDER_CHANGED
    assert verify_cache_entry({"n_snps": 3}, m1) == CacheVerificationState.CACHE_UNVERIFIABLE


def test_five_gates_reconciliation_and_capability_negotiation() -> None:
    # E097-25: Execution PASS + empirical scientific FAIL
    g = evaluate_five_gates(
        execution_completed=True,
        origin=EvidenceOrigin.EMPIRICAL_DERIVED,
        scientific_supported=False,
    )
    assert g.g0_execution == GateStatus.PASS
    assert g.g3_scientific_support == GateStatus.FAIL
    assert not g.empirical_promotion_allowed

    # Simulated study -> G1 FAIL, G3 PROHIBITED
    g_sim = evaluate_five_gates(
        execution_completed=True,
        origin=EvidenceOrigin.SIMULATED,
        scientific_supported=True,
    )
    assert g_sim.g0_execution == GateStatus.PASS
    assert g_sim.g1_integrity == GateStatus.FAIL
    assert g_sim.g3_scientific_support == GateStatus.PROHIBITED

    # E097-24: Cross-study reconciliation
    recs = reconcile_studies([
        StudyFinding("StudyA", "CACNA1D", "SCZ_LDL_coloc", "H2_CERTIFIED", EvidenceOrigin.EMPIRICAL_DERIVED, "SUBSAMPLED"),
        StudyFinding("StudyD", "CACNA1D", "SCZ_LDL_coloc", "NOT_ROBUST", EvidenceOrigin.EMPIRICAL_DERIVED, "DENSE_UNTHINNED"),
        StudyFinding("StudyC", "CYP27B1", "cross_ancestry_finemap", "H2_CERTIFIED", EvidenceOrigin.SIMULATED, "SIMULATED"),
    ])
    by_ent = {r.entity_id: r for r in recs}
    assert by_ent["CACNA1D"].reconciled_state == "NOT_ROBUST"
    assert by_ent["CACNA1D"].contradiction_detected is True
    assert by_ent["CYP27B1"].reconciled_state == "EXCLUDED_NON_EMPIRICAL"

    # EvidenceStateVector
    vec = EvidenceStateVector(
        association=EvidenceAxisState.SUPPORTED,
        pairwise_colocalization=EvidenceAxisState.LOCALIZED_SUPPORT,
        regional_robustness=EvidenceAxisState.NOT_MET,
    )
    assert vec.to_dict()["regional_robustness"] == "NOT_MET"

    # E097-19: Capability negotiation without silent fallback
    caps = get_capabilities()
    assert "provenance.origin.v1" in caps.supported_methods
    rec = require_capability("provenance.origin.v1")
    assert isinstance(rec, BackendExecutionRecord) and not rec.fallback_used
    with pytest.raises(CapabilityNegotiationError):
        require_capability("nonexistent.capability.v99")


def test_sis101_116_ast_guard_rules() -> None:
    assert len(SIS_RULE_CATALOG) == 16
    bad_code = """
import math
r_val = math.sqrt(r2)
beta = rec["beta"] if ok else rec["z"]
se = rec["se"] if ok else 1.0
try:
    run_backend()
except Exception:
    pass
res = gate(negative_control_passed=True)
p = fisher_exact([[14, 4], [5, 13]])
hit = obj["n_snps"] == expected_snps
"""
    viols = lint_sis_rules(bad_code)
    rule_ids = {v.rule_id for v in viols}
    assert {"SIS103", "SIS104", "SIS106", "SIS107", "SIS108", "SIS110", "SIS111"} <= rule_ids

"""ENTER-SIS 2.0 and ENTER-103E Benchmark Suite (E103-01..04, E103-23, E103-24) for enter-core v2.0.0."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from enter_core import __sis_version__, __version__
from enter_core.cli._app import main as cli_main
from enter_core.contracts import (
    ESI_INVARIANTS,
    AxisAssessment,
    ChromosomeDomain,
    ChromosomeFailureReason,
    DomainCompatibilityError,
    EvidenceGraph,
    EvidenceNode,
    EvidenceOrder,
    EvidenceWitness,
    GateCheckState,
    GenomeDomainContract,
    MeasurementAvailability,
    MeasurementMatrix,
    QuantityKind,
    ReplicationKind,
    SampleIdentity,
    ScientificEvidence,
    ScientificQuantity,
    StudyDesign,
    can_promote_gate,
    compare_evidence,
    validate_donor_hierarchy,
    validate_operation,
    verify_invariants,
)
from enter_core.governance.cache import (
    CacheEntryStatus,
    CacheLayer,
    ScientificCacheKey,
    verify_cache_eligibility,
)
from enter_core.governance.strict_json import dumps_strict
from enter_core.provenance.backend_trace import (
    BackendStatus,
    emit_backend_certificate,
)


class TestEnterCoreV200SIS2(unittest.TestCase):
    def test_version_and_sis_2_0(self) -> None:
        self.assertEqual(__version__, "2.1.0")
        self.assertEqual(__sis_version__, "2.0")
        self.assertEqual(len(ESI_INVARIANTS), 18)

    def test_e103_01_missing_gene_never_converted_to_zero(self) -> None:
        mat = MeasurementMatrix.from_records(
            row_ids=["D1", "D2"],
            col_ids=["CYSLTR1", "PDE4C"],
            records={"D1": {"CYSLTR1": 0.0}, "D2": {"CYSLTR1": 2.4}},
            measured_cols={"CYSLTR1"},
            source_identity="GSE147424",
        )
        self.assertEqual(mat.availability[0][0], MeasurementAvailability.OBSERVED_ZERO)
        self.assertEqual(mat.availability[0][1], MeasurementAvailability.NOT_MEASURED)
        self.assertEqual(len(mat.column_observed_values("PDE4C")), 0)
        self.assertEqual(mat.column_observed_values("CYSLTR1").tolist(), [0.0, 2.4])
        audit = mat.to_audit_dict()
        self.assertEqual(audit["n_observed_zero"], 1)
        self.assertEqual(audit["n_not_measured"], 2)

    def test_core_01_prediction_weight_rejected_for_cis_mr(self) -> None:
        pw = ScientificQuantity(
            kind=QuantityKind.PREDICTION_WEIGHT,
            entity_id="FLG",
            molecular_phenotype="gene_expression",
            scale="standardized_weight",
            units="weight",
            source_dataset="GTEx_v8_MASHR",
            uncertainty_provenance="synthetic",
        )
        res = validate_operation("cis_mr", pw)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "INVALID_INPUT_DOMAIN")
        self.assertEqual(res.code, "PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT")
        with self.assertRaises(DomainCompatibilityError):
            validate_operation("cis_mr", pw, raise_on_error=True)

        eqtl = ScientificQuantity(
            kind=QuantityKind.EQTL_BETA,
            entity_id="FLG",
            molecular_phenotype="gene_expression",
            scale="beta",
            units="sd_per_allele",
            source_dataset="eQTL_Catalogue_Skin",
            uncertainty_provenance="empirical",
        )
        self.assertTrue(validate_operation("cis_mr", eqtl).valid)

    def test_e103_02_boolean_not_serialized_as_integer(self) -> None:
        payload = {"steiger_correct": True, "replicated": False, "count": 1}
        raw = dumps_strict(payload)
        parsed = json.loads(raw)
        self.assertIs(parsed["steiger_correct"], True)
        self.assertIs(parsed["replicated"], False)
        self.assertIs(type(parsed["count"]), int)

    def test_e103_03_failed_download_cache_rejected_and_replication_invalidates(self) -> None:
        k_primary = ScientificCacheKey(
            data_digest="sha256:finngen_only",
            config_digest="sha256:cfg1",
            method_digest="sha256:ldsc_v3",
            policy_digest="sha256:sis2",
            version_digest="2.1.0",
            layer=CacheLayer.L3_STATISTICAL,
        )
        k_with_rep = ScientificCacheKey(
            data_digest="sha256:finngen_plus_rep",
            config_digest="sha256:cfg1",
            method_digest="sha256:ldsc_v3",
            policy_digest="sha256:sis2",
            version_digest="2.1.0",
            layer=CacheLayer.L3_STATISTICAL,
        )
        ok_failed, reason_failed = verify_cache_eligibility(
            stored_key=k_primary,
            requested_key=k_primary,
            entry_status=CacheEntryStatus.FAILED_DOWNLOAD,
        )
        self.assertFalse(ok_failed)
        self.assertEqual(reason_failed, "FAILED_DOWNLOAD_NOT_CACHEABLE")

        ok_stale, reason_stale = verify_cache_eligibility(
            stored_key=k_primary,
            requested_key=k_with_rep,
            entry_status=CacheEntryStatus.VALID,
        )
        self.assertFalse(ok_stale)
        self.assertEqual(reason_stale, "CACHE_KEY_MISMATCH_INPUT_OR_POLICY_CHANGED")

    def test_e103_04_backend_execution_certificate_blocks_fallback_certification(self) -> None:
        cert = emit_backend_certificate(
            operation="pairwise_colocalization",
            requested_backend="enter-coloc",
            executed_backend="notebook_fallback",
            implementation_version="0.0.0",
            input_payload={"gene": "IL1RL1"},
            output_payload={"pp_h4": 0.484},
            backend_status=BackendStatus.VALIDATED,
        )
        self.assertTrue(cert.fallback_used)
        self.assertEqual(cert.backend_status, BackendStatus.EXECUTED)
        self.assertEqual(cert.validation_status, "FALLBACK_EXECUTED")

    def test_core_03_donor_hierarchy_rejects_library_fallback(self) -> None:
        design = StudyDesign(
            study_id="GSE197023",
            independent_unit="donor",
            sampling_unit="slide",
            repeated_measure_unit="biopsy",
            treatment_assignment="observational",
            paired=True,
            longitudinal=False,
            randomized=False,
        )
        samples = [
            SampleIdentity("GSE197023", "AD1", "V1", "B1", "GSM1", "VERIFIED_MANIFEST", "lesional"),
            SampleIdentity("GSE197023", "AD1", "V1", "B2", "GSM2", "VERIFIED_MANIFEST", "nonlesional"),
            SampleIdentity("GSE197023", "GSM3", "V1", "B3", "GSM3", "REGEX_FALLBACK", "lesional"),
        ]
        audit = validate_donor_hierarchy(samples, design=design)
        self.assertFalse(audit.valid)
        self.assertEqual(audit.library_equals_donor_count, 1)
        self.assertEqual(audit.paired_donors, ("AD1",))
        self.assertEqual(audit.unpaired_donors, ("GSM3",))

    def test_core_04_evidence_graph_separates_cross_tissue_from_independent_replication(self) -> None:
        g = EvidenceGraph()
        g.add_node(EvidenceNode("n1", "cis_mr", "FinnGen_R12", "GTEx_Skin_Sun", "Skin_Sun"))
        g.add_node(EvidenceNode("n2", "cis_mr", "FinnGen_R12", "GTEx_Skin_NoSun", "Skin_NoSun"))
        g.add_node(
            EvidenceNode(
                "n3",
                "cis_mr",
                "GCST90244787",
                "GTEx_Skin_Sun",
                "Skin_Sun",
                constituent_cohorts=("FinnGen_R12", "UKB"),
            )
        )
        g.add_node(EvidenceNode("n4", "cis_mr", "Indep_AD_Cohort", "Indep_eQTL", "Skin"))
        summary = g.summarize_replication(primary_node_id="n1")
        self.assertEqual(summary.n_cross_tissue_consistent, 1)
        self.assertEqual(summary.n_overlapping_confirmations, 1)
        self.assertEqual(summary.n_independent_replications, 1)
        self.assertEqual(g.classify_pair(g.nodes[0], g.nodes[2]).kind, ReplicationKind.SHARED_EXPOSURE_COHORT)

    def test_e103_23_and_e103_24_fail_closed_gates_and_partial_order_evidence(self) -> None:
        ok, blocking = can_promote_gate(
            {"umi_adjusted": GateCheckState.PASS, "empirical_null": GateCheckState.MISSING}
        )
        self.assertFalse(ok)
        self.assertIn("empirical_null:MISSING", blocking)

        def _make_ev(entity: str, assoc_rank: int, loc_rank: int, clin_rank: int) -> ScientificEvidence:
            return ScientificEvidence(
                entity_id=entity,
                measurement=AxisAssessment("measurement", "MEASUREMENT.VALID", 2),
                association=AxisAssessment("association", "ASSOCIATION.SUPPORTED", assoc_rank),
                localization=AxisAssessment("localization", "COLOC.H4", loc_rank),
                replication=AxisAssessment("replication", "REPLICATION.NOT_RUN", 0),
                robustness=AxisAssessment("robustness", "MODERATE", 1),
                temporal=AxisAssessment("temporal", "NOT_EVALUATED", 0),
                mechanism=AxisAssessment("mechanism", "MECHANISM.NOT_TESTED", 0),
                clinical=AxisAssessment("clinical", "CLINICAL.OBSERVED", clin_rank),
            )

        cysltr2 = _make_ev("CYSLTR2", assoc_rank=3, loc_rank=1, clin_rank=0)
        cysltr1 = _make_ev("CYSLTR1", assoc_rank=1, loc_rank=2, clin_rank=2)
        self.assertEqual(compare_evidence(cysltr2, cysltr1), EvidenceOrder.INCOMPARABLE)
        self.assertEqual(cysltr1.bar_increment, 0)

        inv_ok, inv_errs = verify_invariants({"ESI-001": True, "ESI-002": False})
        self.assertFalse(inv_ok)
        self.assertTrue(any("ESI-002" in e for e in inv_errs))

        chrx = GenomeDomainContract(
            genome_build="GRCh38",
            chromosome_domain=ChromosomeDomain.CHRX_PAR1,
            reference_panel="1000G_EUR",
            method_validated_for_domain=False,
            failure_reason=ChromosomeFailureReason.PAR_REFERENCE_UNAVAILABLE,
        )
        self.assertFalse(chrx.is_eligible())

    def test_cli_v200_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            study = p / "study.json"
            study.write_text(
                json.dumps(
                    {
                        "study": {"id": "103E", "schema": "ENTER-SIS-2.0"},
                        "governance": {"bar_increment": 0, "missingness": "strict"},
                    }
                )
            )
            self.assertEqual(cli_main(["validate-study", str(study)]), 0)
            ledger = p / "ledger.json"
            ledger.write_text(
                json.dumps(
                    {
                        "witnesses": [
                            {"witness_id": "w1", "state": "PASS"},
                            {"witness_id": "w2", "state": "MISSING"},
                        ]
                    }
                )
            )
            self.assertEqual(cli_main(["verify-witnesses", str(ledger)]), 1)


if __name__ == "__main__":
    unittest.main()

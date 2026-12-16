"""Unit tests for enter-core v0.6.0 upgrades."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np
import pytest

import enter_core
from enter_core.coloc.hyprcoloc import compute_pairwise_coloc_pph4, stratify_hyprcoloc_tier
from enter_core.cross_ancestry.ld_decoupling import (
    classify_cross_ancestry_ld_decoupling,
    compute_matched_pair_r2,
)
from enter_core.governance.paths import bounded_glob
from enter_core.lint.ast_guard import FUSE_SAFE_PLUGINS, RULE_CODES, lint_python_source
from enter_core.meta.residualize import dual_cohort_confounder_residualize, extract_stat_vector
from enter_core.perturbation.sigcom_client import (
    aggregate_stack_live_scores,
    http_post_json_diag,
    match_pert_scores_to_agents,
)
from enter_core.spatial.visium_io import pivot_spatiallibd_long_to_donor_contrast
from enter_core.types.lifted import (
    Lifted,
    MissingReason,
    is_missing_token,
    parse_lifted_scalar,
    serialize_lifted_value,
)


def test_version_060() -> None:
    assert enter_core.__version__ == "2.1.0"


def test_parse_lifted_scalar_missing_sentinel_roundtrip() -> None:
    assert is_missing_token("MissingSentinel('NO_OVERLAP_SNPS')")
    parsed = parse_lifted_scalar("MissingSentinel('NO_OVERLAP_SNPS')")
    assert parsed.is_missing
    assert MissingReason.NO_OVERLAP_SNPS in parsed.reasons

    obs = parse_lifted_scalar("3.14159")
    assert not obs.is_missing
    assert math.isclose(obs.unwrap(), 3.14159)

    tok = serialize_lifted_value(Lifted.missing(MissingReason.NO_OVERLAP_SNPS))
    assert tok.startswith("MissingSentinel(")
    assert parse_lifted_scalar(tok).is_missing


def test_stratify_hyprcoloc_tier_blocks_secondary_only_promotion() -> None:
    n = 30
    se = np.full(n, 0.05)
    b_ldl = np.zeros(n)
    b_hdl = np.zeros(n)
    b_scz_null = np.zeros(n)
    b_scz_hit = np.zeros(n)
    b_ldl[10] = 0.45
    b_hdl[10] = -0.42
    b_scz_hit[10] = 0.40

    out_null = stratify_hyprcoloc_tier(
        {"SCZ": b_scz_null, "LDL": b_ldl, "HDL": b_hdl},
        {"SCZ": se, "LDL": se, "HDL": se},
        anchor_trait="SCZ",
        min_coloc_pph4=0.80,
    )
    assert out_null.tier != "H2_CERTIFIED_ANCHOR_TRAIT"
    assert not out_null.pairwise_anchor_pass
    assert "HDL" in out_null.pairwise_pph4

    out_hit = stratify_hyprcoloc_tier(
        {"SCZ": b_scz_hit, "LDL": b_ldl, "HDL": b_hdl},
        {"SCZ": se, "LDL": se, "HDL": se},
        anchor_trait="SCZ",
        min_coloc_pph4=0.80,
    )
    assert out_hit.tier == "H2_CERTIFIED_ANCHOR_TRAIT"
    assert out_hit.pairwise_anchor_pass
    assert out_hit.max_anchor_pairwise_pph4 >= 0.80


def test_http_post_json_diag_preserves_post_on_307(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, bytes]] = []

    class _FakeResp:
        status = 200
        def __init__(self, body: bytes) -> None:
            self._body = body
        def read(self) -> bytes:
            return self._body
        def __enter__(self) -> _FakeResp:
            return self
        def __exit__(self, *args: object) -> None:
            return None

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float = 20.0) -> _FakeResp:
            calls.append((req.full_url, req.get_method(), bytes(req.data or b"")))
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    307,
                    "Temporary Redirect",
                    {"Location": "/v1/api/v1/enrich/ranktwosided"},
                    io.BytesIO(b""),
                )
            return _FakeResp(json.dumps({"results": [{"uuid": "u1", "z-sum": -4.2}]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())
    diag = http_post_json_diag("https://example.org/enrich/ranktwosided", {"up_entities": ["CACNA1D"]})
    assert diag.ok
    assert diag.redirects == 1
    assert diag.resolved_url == "https://example.org/v1/api/v1/enrich/ranktwosided"
    assert len(calls) == 2
    assert calls[0][1] == "POST" and calls[1][1] == "POST"
    assert calls[0][2] == calls[1][2]


def test_match_and_aggregate_stack_live_scores() -> None:
    matched = match_pert_scores_to_agents(
        pillar_aliases={"Memantine": ["memantine"], "Sulforaphane": ["sulforaphane"]},
        cns_records=[{"pert_name": "memantine", "cell_line": "NPC", "score": -3.5}],
        hepatic_records=[{"pert_name": "memantine", "cell_line": "HEPG2", "score": -1.2}],
        benchmark_profiles={"Memantine": (-2.0, -0.5), "Sulforaphane": (-3.0, -1.5)},
    )
    by_name = {m.agent: m for m in matched}
    assert by_name["Memantine"].provenance == "LIVE_SIGCOM_L1000"
    assert by_name["Memantine"].n_neural_hits == 1
    assert by_name["Sulforaphane"].provenance == "BENCHMARK_FALLBACK"

    stack = aggregate_stack_live_scores(
        stack_name="CGR_Stack",
        components=["Memantine", "Sulforaphane"],
        agent_scores=by_name,
    )
    assert stack.provenance == "LIVE_SIGCOM_COMPOSITE(1/2)"
    assert math.isclose(stack.cns_efficacy_z, -3.5)


def test_matched_pair_ld_decoupling_and_quarantines() -> None:
    ld = np.array([[1.0, 0.9], [0.9, 1.0]])
    r2 = compute_matched_pair_r2(ld, ["rs1", "rs2"], "rs1", "rs2")
    assert math.isclose(r2, 0.81)

    res_hi = classify_cross_ancestry_ld_decoupling(snp_pair=("rs1", "rs2"), r2_eur=0.82, r2_afr=0.05, eps_op=0.33)
    assert res_hi.classification == "HIGH_AFR_DECOUPLING"
    assert not res_hi.quarantined

    res_mhc = classify_cross_ancestry_ld_decoupling(
        snp_pair=("rs1", "rs2"), r2_eur=0.26, r2_afr=0.23, eps_op=0.66, is_mhc=True
    )
    assert res_mhc.classification == "MHC_EPS_OP_QUARANTINED"
    assert res_mhc.quarantined

    res_inv = classify_cross_ancestry_ld_decoupling(snp_pair=("rs1", "rs2"), r2_eur=0.17, r2_afr=0.60, eps_op=0.50)
    assert res_inv.classification == "COMPLEX_HAPLOTYPE_QUARANTINED"
    assert res_inv.inverted_ld_flag


def test_visium_pivot_and_dual_cohort_residualize() -> None:
    rows = [
        {"BrNum": "Br1", "spatialLIBD": "Layer2", "score": 2.0},
        {"BrNum": "Br1", "spatialLIBD": "Layer5", "score": 0.5},
        {"BrNum": "Br2", "spatialLIBD": "Layer3", "score": 1.8},
        {"BrNum": "Br2", "spatialLIBD": "Layer6", "score": 0.8},
    ]
    piv = pivot_spatiallibd_long_to_donor_contrast(rows)
    assert piv.n_donors == 2
    assert np.allclose(piv.delta_lam, [1.5, 1.0])

    scz_vec, col = extract_stat_vector(
        [{"gene": f"G{i}", "beta_re": 0.1 * i, "se_re": 0.05} for i in range(1, 8)],
        convert_beta_se_to_z=True,
    )
    assert col == "beta_re/se_re"
    ap_vec = {f"G{i}": 0.2 * i for i in range(1, 8)}
    dual = dual_cohort_confounder_residualize(
        target_by_gene=scz_vec,
        confounder_by_gene=ap_vec,
        cohort_maps={"106AvE": scz_vec},
        rng=np.random.default_rng(42),
    )
    assert dual["106AvE"] is not None


def test_bounded_glob_and_ec005_ast_rule(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").mkdir()
    (tmp_path / "a" / "b" / "c").mkdir()
    f1 = tmp_path / "a" / "hit1.csv"
    f2 = tmp_path / "a" / "b" / "hit2.csv"
    f3 = tmp_path / "a" / "b" / "c" / "too_deep.csv"
    for f in (f1, f2, f3):
        f.write_text("x\n1\n", encoding="utf-8")

    hits = bounded_glob(tmp_path, ["*.csv"], max_depth=2)
    names = [p.name for p in hits]
    assert "hit1.csv" in names and "hit2.csv" in names
    assert "too_deep.csv" not in names

    with pytest.raises(ValueError):
        bounded_glob(tmp_path, ["*.csv"], max_depth=3)

    assert "EC005" in RULE_CODES
    viols = lint_python_source("import os\nfor r, d, f in os.walk('/tmp'): pass\n", plugins=FUSE_SAFE_PLUGINS)
    assert any(v.rule_id == "EC005" for v in viols)

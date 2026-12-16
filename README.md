# enter-core `v2.1.0`

**Audited statistical, missingness-aware, and governance-enforced computational genetics library implementing the ENTER Scientific Interface Standard (`ENTER-SIS 2.0`).**

`enter-core` provides mathematically verified statistical kernels, typed missingness algebra ($\perp_{\text{MISS}} \neq 0.0$), deep-immutable result envelopes with transitive provenance, and machine-verified claims governance for computational genetics, colocalization, LD matrix conditioning, meta-analysis, cross-ancestry geometry, spatial transcriptomics, and perturbation signature analysis.

## Scientific Discipline & Invariants

1. **Missingness Is Never Zero ($\perp_{\text{MISS}} \neq 0.0$)**: Unavailable, underpowered, non-finite, or unaligned quantities are represented via `Lifted[T]`, `LiftedVector`, and `LiftedMatrix` with explicit `MissingReason` tags—never silently coerced to `0.0` or identity-padded LD blocks.
2. **Non-Transfer Lock (`BAR_INCREMENT = 0`)**: Genetic association, fine-mapping, colocalization, and computational perturbation reversal never automatically establish causal proof or clinical efficacy/safety.
3. **Full `float64` Internal Precision**: All numerical kernels compute in full IEEE-754 `float64` (with log-space tail arithmetic) without internal rounding; rounding is restricted strictly to display formatters (`format_estimate`, `format_probability`, `format_correlation`, `format_interval`, `format_diagnostic`).
4. **Deep Immutability & Transitive Provenance**: `Result` and `ScientificResult` envelopes deep-freeze mappings (`MappingProxyType`) and NumPy arrays (`writeable = False`), and propagate upstream taint flags idempotently via `Result.with_upstream()`.
5. **Experimental Quarantine**: Descriptive physics/geometry analogies live exclusively under `enter_core.experimental` and are blocked from all 18 production packages via `import-linter` contracts.

## Installation

```bash
pip install enter-core
# With governance, reference oracle, and dev extras:
pip install "enter-core[governance,reference,dev]"
```

## Scientific Capability Matrix (`ENTER-SIS 2.0`)

| Domain | Key Entry Points | Core Guarantees |
|---|---|---|
| **Layer 0: Types & RNG** | `Lifted`, `LiftedVector`, `LiftedMatrix`, `PValue`, `Result`, `ScientificResult`, `GeneticEvidence`, `named_rng`, `get_capabilities` | Typed missingness, log-space p-values, deep immutability, order-independent SHA-256 RNG streams |
| **Layer 1: Numerics** | `logaddexp`, `logdiffexp`, `log1mexp`, `logp_to_z`, `solve_linear_system`, `nearest_correlation_higham`, `spectral_paving_regularize`, `NumericalPolicy` | Exact log-space tail stability, Cholesky $\to$ QR $\to$ SVD hierarchy with backward-error diagnostics |
| **Colocalization** | `compute_hyprcoloc`, `compute_hyprcoloc_result`, `compute_pairwise_coloc_lifted`, `stratify_hyprcoloc_tier`, `ColocalizationPrior`, `promote_h1_to_h2` | Exact $O(M)$ two-trait H3, matched joint/pairwise priors, explicit $K > 12$ approximation flagging, `UNDETERMINED` on missing joint PP |
| **LD & PLINK 1.9** | `read_plink_ld_matrix`, `align_alleles_detailed`, `kriging_angular_discrepancy`, `relative_ld_difference`, `effective_num_tests` | Compact retained-variant LD (no identity padding), raw vs. opt-in regularized LD split, palindrome & duplicate BIM guards |
| **Meta-Analysis & Residualization** | `pool_effects`, `harmonise_alleles`, `residualize_confounder_signature`, `dual_cohort_confounder_residualize`, `leave_one_gene_out_jackknife`, `steiger_dependent_r_test`, `extract_stat_vector` | Corrected $\sqrt{w}$ Huber IRLS, adjusted-only residualization, $O(n)$ all-deletion sign-flip LOGO audit, 3x3 PSD Steiger check, scale-mixing protection |
| **Cross-Ancestry & Subspace** | `gavish_donoho_effective_rank`, `normalized_fragmentation_entropy`, `calibrated_deattenuated_r_detailed`, `rank1_lrt`, `deattenuated_rg` | Explicit `EntropyNormalization`, raw + bounded deattenuation preservation, missing rank $\neq 0$ |
| **Perturbation & Spatial** | `score_dual_signature_reversal`, `eligible_signature_pareto_frontier`, `score_l1000_reversal`, `clipped_voronoi_weights`, `cr2_cluster_se`, `wild_cluster_bootstrap` | Explicit `COMPUTATIONAL_SIGNATURE` non-clinical scope, CR2 Satterthwaite SEs, donor-level clustering |
| **Governance & Claims** | `REGISTRY`, `compile_register_json`, `dumps_strict`, `lint_path` | Canonical runtime JSON claims register, AST evidence verification, strict NaN/Inf-rejecting JSON |

## Quickstart

```python
import numpy as np
from enter_core import (
    ColocalizationPrior,
    compute_hyprcoloc_result,
    get_capabilities,
    named_rng,
    solve_linear_system,
)

# 1. Inspect ENTER-SIS 2.0 capabilities
caps = get_capabilities()
print(caps.version, caps.sis_version, caps.claim_registry_digest[:12])

# 2. Multi-trait colocalization with unified prior and deep-immutable envelope
rng = named_rng(2026, analysis_id="demo", method_id="coloc", hypothesis_id="locus1")
betas = rng.normal(0.0, 0.1, size=(2, 25))
ses = np.full((2, 25), 0.1)
betas[:, 7] = 0.65
prior = ColocalizationPrior(trait_prior=1e-4, shared_prior=1e-5, conditional_prior=None)
res = compute_hyprcoloc_result(betas, ses, [f"rs{i}" for i in range(25)], ["traitA", "traitB"], prior=prior)
print(res.value.pp_coloc, res.flags)

# 3. Audited linear solve
sol = solve_linear_system(np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0]), symmetric_pd=True)
print(sol.solver, sol.backward_error)
```

## CLI Reference

```bash
python -m enter_core.cli.main version             # Package & schema versions
python -m enter_core.cli.main doctor              # Environment & dependency audit
python -m enter_core.cli.main capabilities        # ENTER-SIS 2.0 capability JSON
python -m enter_core.cli.main lint src/           # Scientific AST guardrails
python -m enter_core.cli.main claims validate     # Validate 55 registered claims
python -m enter_core.cli.main claims collect      # AST-verify all test evidence paths
python -m enter_core.cli.main claims report       # Claims status & verification summary
python -m enter_core.cli.main result validate f.json  # Validate strict result envelope
python -m enter_core.cli.main release readiness   # Go/No-Go release readiness JSON
```

## Documentation

- [ENTER-SIS 2.0 Specification](docs/ENTER_SIS_1_0.md)
- [Release Criteria & Governance Gates](docs/RELEASE_CRITERIA.md)
- [Changelog](CHANGELOG.md)

## v2.1.0 (ENTER-SIS 2.0 Plan I & II Complete)
- Added `enter_core.study_stats` (EC-1/EC-2): `bh_fdr_array`, `acat_array`, `mr_wald_ratio`, `mr_ivw`, and `steiger_directionality_test`.
- Added `enter_core.contracts.semantic_registry` (EC-3/EC-4/EC-7..EC-14): canonical semantic registry, multidimensional availability algebra, uncertainty & parameter-kind type system, execution witnesses, precision budgets, calibration scope certificates, `ScientificResultV2`, and study manifest validation.
- Added Scientific Claim Linter 2.0 (`ENT201`–`ENT220`), `compatibility.toml`, and GitHub Actions CI.

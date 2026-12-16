## [2.1.0] - 2026-12-16
- Implemented Plan I (EC-1..EC-6) and Plan II (EC-7..EC-14): array-level BH/ACAT wrappers, typed MR primitives & sample-size Steiger directionality, canonical semantic registry, availability algebra, execution witnesses, precision certificates, calibration scope certificates, study manifest validator, ENT201-ENT220 linter, compatibility.toml, and CI.

# Changelog

All notable changes to `enter-core` are documented in this file.

## [1.0.0] - 2026-12-14

### Major Release — ENTER Scientific Interface Standard (`ENTER-SIS 1.0`)

Completes the full `v0.6.1 -> v1.0.0` roadmap (`EC-001` through `EC-100`) with zero-tolerance missingness semantics, independent numerical reference verification, and machine-enforced governance.

#### Layer 0: Core Types, Provenance & Capabilities
- Added `ScientificResult` (v2.0 result envelope) with `ResultStatus`, `NumericalStatus`, `UncertaintyStatus`, `ValidationStatus`, `StatisticalScope`, and `ProvenanceNode`.
- Enforced recursive deep immutability (`MappingProxyType`, read-only NumPy arrays, tuples) on `Result` and `Provenance`, rejecting raw string `Flag.detail` payloads (`EC-002`, `EC-030`).
- Made `Result.with_upstream()` idempotent, order-invariant, and transitive, and added deterministic `Result.scientific_digest()`.
- Added immutable `LiftedVector`/`AlignedVector` and `LiftedMatrix`, `Availability`, `StatisticScale`, `Lifted.of_int()`, and expanded `MissingReason`.
- Added multidimensional `GeneticEvidence` with `project_tier()` and lossless `to_dict()`/`from_dict()` round-trip (`BAR_INCREMENT = 0`).
- Added order-independent SHA-256 `named_rng()` and `RandomStreamPolicy`.
- Added `CoreCapabilities`, `SUPPORTED_METHODS`, `get_capabilities()`, and `check_capabilities()` (`ENTER-SIS 1.0`).

#### Layer 1: Numerics & Solvers
- Added `NumericalPolicy`, `ComputeBudget`, `CovarianceUncertaintyKind`, `OperatorNormBound`, and display formatters (`format_estimate`, `format_probability`, `format_correlation`, `format_interval`, `format_diagnostic`).
- Expanded `enter_core.numerics.logspace` with `logaddexp`, `logdiffexp`, `log1mexp`, `logmeanexp`, `signed_logsumexp`, `two_sided_logp`, `z_to_logp`, `logp_to_z`, and `log_probability_ratio`.
- Added `solve_linear_system()` implementing the Cholesky $\to$ QR $\to$ SVD hierarchy with rank, condition number, residual norm, and backward-error diagnostics.

#### Scientific Kernel Fixes (`EC-001` – `EC-032`)
- **Colocalization (`coloc.hyprcoloc`)**: Fixed missing-result typed `FlagCode.HYPRCOLOC_MISSING` with dict detail; added `ColocComputationMode` and `ColocalizationPrior` unifying joint and pairwise priors; replaced $O(M^2)$ two-trait H3 with exact $O(M)$ `logdiffexp`; flagged $K > 12$ reduced-subset approximations (`HYPRCOLOC_APPROXIMATE`); fixed `stratify_hyprcoloc_tier` to return `"UNDETERMINED"` when joint PP is missing; removed internal rounding.
- **LD & PLINK (`ld.plink`)**: Switched `read_plink_ld_matrix` to compact retained-variant LD (no identity padding for unobserved variants); separated raw LD from opt-in `regularize=False`; returned `mean_missing_rate=None` / `Lifted.missing` on failed reads; fixed call-rate threshold to `math.ceil`; enforced `duplicate_policy="reject"`; added palindrome and incomplete-allele guards in `align_alleles_detailed`; added canonical `kriging_angular_discrepancy` / `conditional_prediction_discrepancy` aliases and `[0, 1]`-validated `relative_ld_difference`.
- **Meta-Analysis & Residualization (`meta.residualize`)**: Corrected Huber IRLS weighting to $\sqrt{w}$ matching the Huber M-estimation normal equations; added `RobustRegressionResult`; restricted `residualized_z` to adjusted shared genes and recorded `unadjusted_genes`; fixed `dual_cohort_confounder_residualize`; upgraded `leave_one_gene_out_jackknife` to $O(n)$ all-deletion sign-consistency checks; added 3x3 correlation matrix PSD determinant guard in `steiger_dependent_r_test`; added `strict_single_scale` guard in `extract_stat_vector`.
- **Cross-Ancestry (`cross_ancestry.subspace`)**: Added explicit `EntropyNormalization` (`FULL_DIMENSION`, `POSITIVE_SUPPORT`, `UNNORMALIZED`); distinguished missing rank (`effective_rank_lifted`) from rank zero; added `DeattenuationResult` and `calibrated_deattenuated_r_detailed()` preserving raw values alongside bounded values.
- **Perturbation (`perturbation.dual_backfire`)**: Added non-clinical computational signature aliases (`SignatureReversalRow`, `eligible_signature_pareto_frontier`, `score_dual_signature_reversal`) and explicit `COMPUTATIONAL_SIGNATURE` scope flags (`clinical_efficacy_established=False`, `clinical_safety_established=False`).

#### Governance, Claims, CLI & CI
- Compiled canonical runtime `src/enter_core/claims/register.json` from `register.yaml`, reconciled `META.RESIDUALIZE_SIGNATURE` and `LD.KRIGING_COUPLED`, and added AST test-symbol verification (`enter claims collect`), which caught and repaired a stale test symbol reference in `COMBINE.STOUFFER_CORRELATED`.
- Expanded `import-linter` experimental quarantine contract to all 18 production packages.
- Added CLI subcommands: `version`, `doctor`, `capabilities`, `claims collect`, `claims report`, `result validate`, and `release readiness`.
- Added 6 GitHub Actions workflows (`ci.yml`, `scientific-invariants.yml`, `claims-validation.yml`, `reference-parity.yml`, `calibration-nightly.yml`, `release.yml`) and 30 new unit, reference oracle, calibration, and mathematical mutation tests (119 total passing).

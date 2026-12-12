# `enter-core` v0.4.0

Audited, fail-closed statistical, evidence-type, and governance kernel shared by `cgr-enter` and `enter-twas`.

## Installation

Until `enter-core` is published to PyPI with Trusted Publishing, install directly from GitHub:

```bash
pip install "git+https://github.com/cheungngo/enter-core@v0.4.0"
# Optional extras:
pip install "enter-core[all] @ git+https://github.com/cheungngo/enter-core@v0.4.0"
```

## Ecosystem Compatibility

| `enter-core` | `cgr-enter` | `enter-twas` | Shared Guarantees |
|---|---|---|---|
| `0.4.0` | `>=5.2.0` | `>=1.6.0` | `BAR_INCREMENT = 0`, ADR-002 log-space ACAT, ADR-003 L1000, ADR-005 quarantine |

## CLI

```bash
enter lint src/
enter claims validate
enter claims table --format latex
enter verify --config caches.yaml --data-root /path/to/data --lock lock.json
```

## What's New in v0.4.0 (Promoted from Study 086S & 086S-O Pipelines)

- **Multi-Trait Colocalization (`enter_core.coloc.hyprcoloc`):** `compute_hyprcoloc` (Wakefield log-ABF $K$-trait joint colocalization with `PP_coloc`, `PP_regional`, candidate SNP, and strict `Lifted.missing` on degenerate inputs).
- **Allele-Aligned PLINK LD, Coupled Kriging & AFR Decoupling (`enter_core.ld.plink`):** Pure-numpy PLINK 1.9 `.bed/.bim/.fam` reader (`read_plink_ld_matrix`) with exact/swapped/complement strand alignment (`align_allele_sign`) and Kriging lead-LD fallback; local vs. global `kriging_ld_eps_op_coupled` (`max_{j!=i}|R_ij| >= 0.10`); and `afr_ld_decoupling_index` ($1 - r^2_{\text{AFR}}/r^2_{\text{EUR}}$).
- **Dual-Backfire Perturbation Screen & Efficacy-Gated Pareto (`enter_core.perturbation.dual_backfire`):** `score_dual_backfire_reversal` (efficacy + inflammatory & LTP guards + explicit-RNG sign-flip `perm_p`) and `efficacy_gated_pareto_frontier` (requiring `efficacy > 0`, `net_score > 0`, and `not backfire_flag`).
- **Confounder Residualization, LOGO Jackknife & Steiger Z (`enter_core.meta.residualize`):** `residualize_confounder_signature` (OLS adjustment with bootstrap 95% CIs for chronic antipsychotic DE), `leave_one_gene_out_jackknife` (polygenicity certification), and `steiger_dependent_r_test`.
- **Multi-Axis Subspace Rank & Entropy (`enter_core.cross_ancestry.subspace`):** `gavish_donoho_effective_rank`, `normalized_fragmentation_entropy`, and `calibrated_deattenuated_r`.
- **Claims Register (`src/enter_core/claims/register.yaml`):** All 12 new primitives registered with formal `@claim(...)` scope, non-transfer locks (`BAR_INCREMENT = 0`), and reference tests.

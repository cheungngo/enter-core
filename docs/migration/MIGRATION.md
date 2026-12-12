# Migration Guide: `cgr_enter v5.3.0.0.0` & `Enter-TWAS v1.7.0.0` -> `enter_core`

## API Mapping & Behavior Changes

| cgr_enter v5.3.0 | Enter-TWAS v1.7.0 | `enter_core` | Behavior Change |
|---|---|---|---|
| `acat_combine` | `cauchy_acat` | `enter_core.combine.acat` | Log-space `PValue`; exact `1/tan(pi*p)` and `atan2(1, T)/pi`; weight validation. Avoids underflow at `T > 1e8` and `|z| > 38`. |
| `frame_perturbed_stouffer` | LD sensitivity Stouffer | `combine.stouffer.correlated_stouffer` + `weyl_stouffer_interval` | Requires block bootstrap over LD blocks (row-iid raises); reports unconditional size bound `alpha + (1 - q_b)` and `GRH-v9`/`Oai119/A` diagnostics. |
| `two_level_bb_select` | fixed-alpha ACAT screen | `multitest.bb2014` | Bonferroni family p under `ARBITRARY` within-dependence (B1); conservative BY adjustment under `ARBITRARY` family dependence (B2); all-or-none `screen_pvalues` (B3). |
| `harmonise_alleles` | `harmonize_alleles` | `meta.harmonise_alleles` | Incompatible alleles raise first (H1); swaps flip both `beta` and `eaf` (H2); `MAF` rejected as `EAF` for palindromes (H3). |
| `pool_typed_effects` | `BackwardIntertwinerCascade` | `meta.pool_effects` + `cascade_holonomy_audit` | Conflicting `corr` + non-GLS raises (H4); GLS reports generalized Q + condition number flag (H5); no cross-layer beta pooling (H6); `Oai140` sample-size floor flag. |
| `check_h1_to_h2_promotion` | gate with TAP block | `coloc.promote_h1_to_h2` | Rejects float `cone_compatible` (L1); returns `H0_NO_EVIDENCE` when unassociated (L2); gene-specific cohort replication policy (L3); HEIDI SNP floor (L4); refuses `ExperimentalResult` (ADR-005). |
| `huber_l1000_reversal` (`delta=2.0`, `-`) | `score_l1000_reversal` (`delta=3.0`, `+`) | `perturbation.score_l1000_reversal` | **Enter-TWAS sign flips** to CMap convention (`NEGATIVE_IS_REVERSAL`), `delta -> 2.0`; compound null is primary, VIF gene-sampling null is secondary. |
| `LiftedValue` | `MissingSentinel` | `types.Lifted` | `==`, `<`, `bool()`, `float()` raise `TypeError`; use `.same_as()` / `.is_missing` / `.unwrap()`. No default missing reason. |
| `governance.*`, `cli` | `DualLedgerExporter` | `governance`, `enter` CLI | Fail-closed strict mode by default (G1-G12); `pin --force` archives old lock; confined paths reject `..` and escaping symlinks; `Oai272/A` bit-gap accounting. |
| `ast_guard` | `ast_guard` | `lint` | Plugin rules covering `.get(k, 0)`, `x or 0`, `np.where(isnan, ..., 0)`, `nansum`/`nanmean`, `fill_nan`, bare `nan_to_num`, `@claim` placeholder zeros, `BAR_INCREMENT`, and `Enter-Q` experimental import quarantine. |
| `experimental.*` | TAP/CAT(0) in core | `experimental` | Strictly isolated leaf returning `ExperimentalResult` + `ExperimentalWarning`; downgraded to descriptive only. |

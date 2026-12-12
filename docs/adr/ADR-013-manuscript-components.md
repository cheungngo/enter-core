# ADR-013: Incorporation of N. Cheung and OpenAI Manuscript Components from `enter.grok.me`

- **Status:** Accepted (Updated in `enter-core` 0.5.0 per `T666U` audit)
- **Date:** 2026-12-12

## Decision

All manuscript components incorporated into `enter-core` enter strictly as **engineering patterns**, **numerical guards**, **documentary source records**, or **typed separations**. **No manuscript component ever raises evidentiary bars (`BAR_INCREMENT = 0` is structurally enforced by disjoint `GeneticTier` and `ClinicalEvidence` types).** Finite test runs are finite checks, not mathematical certificates.

## Verified `enter.grok.me` Source Index (v0.2.0 – v0.5.0)

| Component / Function | Claim ID / Scope | Source Manuscript(s) | Incorporation Mode | Verification Status |
|---|---|---|---|---|
| `Result.with_upstream` (monotonic taint chaining) | Structural envelope | `I-B-G-Cert-A`, `Oai279-A` | Engineering pattern | Located & implemented |
| `ClaimEntry.proof_sha256` (proof-hash locking) | Claims register | `VPVNP-Lean-Comparator-0`, `Oai279-A` | Engineering pattern | Located & implemented |
| `kl_chernoff_sequential_pvalue` | `NUMERICS.KL_SEQUENTIAL` | `Enter-FTQC-KL-Clamp-Covering-A` (local pack) | Engineering pattern | Located & implemented |
| `block_diagonal_r_paving` | `NUMERICS.BLOCK_R_PAVING` | `Oai300-Paving-Audit-A` (local pack), `GRH-v9` | Engineering pattern | Local pack (not in live 18 Oai* registry) |
| `finite_sample_op_bound` | `COMBINE.FINITE_SAMPLE_OP_BOUND` | `Oai069-A`, `Oai211-A`, `Oai265-A/B` | Engineering pattern / documentary | Located & implemented |
| `chebyshev_spectral_screen` | `LD.CHEBYSHEV_SCREEN` | `P1-Cheb-A` (local pack) | Engineering pattern | Local pack & implemented |
| `relative_sign_cancellation_audit` | `META.RELATIVE_CANCEL` | `P2-Rel-Cancel-ST`, `P2-Intertwiner-A` (local packs) | Engineering pattern | Local pack & implemented |
| `moment_quotient_outlier_screen` | `META.MOMENT_QUOTIENT` | `X-Source-Selector-B`, `X-Moment-Quotient-GS-A` (local packs) | Engineering pattern | Local pack & implemented |
| `seesaw_coloc_power_budget` | `COLOC.SEESAW_POWER` | `P12-Seesaw-ST` (local pack) | Engineering pattern | Local pack & implemented |
| `cutoff_stability_certificate` | `RANKING.CUTOFF_CERT` | `X-Cutoff-B` (local pack) | Engineering pattern | Local pack & implemented |
| `compute_hyprcoloc` (exact 2^K subset lattice) | `COLOC.HYPRCOLOC` | `Enter-Coupled-Block-Split-A` (local pack) | Engineering pattern | v0.5.0 implemented |
| `kriging_ld_eps_op_coupled` (Schur Kriging) | `LD.KRIGING_COUPLED` | `P2-GramRate-ST` (local pack) | Engineering pattern | v0.5.0 implemented |
| `residualize_confounder_signature` (Huber IRLS) | `META.RESIDUALIZE_SIGNATURE` | `Dual-Ledger-DM-Mind-Obs-A/B` (local pack) | Engineering pattern | v0.5.0 implemented |
| `run_negative_control_suite` | `enter_core.testing` | `VPVNP-Bridge-0` (local pack) | Engineering pattern | v0.5.0 implemented |
| `Lifted` fail-closed missingness & tier non-identification | `types.lifted`, `types.evidence` | `Oai290-A`, `Oai280-A`, `Oai282-A`, `Enter-Q v3` | Typed separation | Located & implemented |

## Study 086S / 086S-O Provenance Notice (T666U Decision D8)

- `Study-086S` and `Study-086S-O` are **package engineering provenance labels only** (identifying originating analysis notebooks). They are **not** registered manuscripts on `enter.grok.me`, are not cited as mathematical premises, and carry no fabricated `.tex` identifiers.

## Cited-But-Not-Located Families (Explicit Documentary Audit)

In accordance with `T665U` and `T666U` claim-discipline audits against the live 314-entry `enter.grok.me` registry (18 OpenAI `Oai*` entries), the following 15 referenced families are **not located** as live companion registry manuscripts and remain marked **`Not located`** (no mathematical claim relies on unverified external text):

- `Study-086S`, `Study-086S-O` — **Provenance only / Not located** on `enter.grok.me`
- `Enter-BioInfo-Methods-A` — **Not located** (local companion methods manuscript)
- `P2-Segre-NEC-A` — **Not located**
- Standalone `KL-Clamp-A` — **Not located** (superseded by local pack `Enter-FTQC-KL-Clamp-Covering-A`)
- `Oai091`, `Oai101`, `Oai122`, `Oai140`, `Oai219`, `Oai222`, `Oai224`, `Oai234`, `Oai239`, `Oai300` — **Not located** in the live 18-entry OpenAI companion registry

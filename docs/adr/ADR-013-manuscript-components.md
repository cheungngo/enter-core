# ADR-013: Incorporation of N. Cheung and OpenAI Manuscript Components from `enter.grok.me`

- **Status:** Accepted (Expanded in `enter-core` 0.2.0)
- **Date:** 2026-12-11

## Decision

All manuscript components incorporated into `enter-core` enter strictly as engineering patterns, numerical guards, documentary source records, or typed separations. **No manuscript component ever raises evidentiary bars (`BAR_INCREMENT = 0` is structurally enforced by disjoint `GeneticTier` and `ClinicalEvidence` types).**

## Verified `enter.grok.me` Source Index (v0.2.0 Additions)

| Component / Function | Claim ID | Source Manuscript(s) on `enter.grok.me` | Verification Status |
|---|---|---|---|
| `Result.with_upstream` (monotonic taint chaining) | Structural envelope | `I-B-G-Cert-A`, `Oai279-A` | Located & implemented |
| `ClaimEntry.proof_sha256` (proof-hash locking) | Claims register | `VPVNP-Lean-Comparator-0`, `MC-RSA-2048-DL` | Located & implemented |
| `kl_chernoff_sequential_pvalue` | `NUMERICS.KL_SEQUENTIAL` | `Enter-FTQC-KL-Clamp-Covering-A` | Located & implemented |
| `block_diagonal_r_paving` | `NUMERICS.BLOCK_R_PAVING` | `Oai300`, `GRH-v9` | Located & implemented |
| `finite_sample_op_bound` | `COMBINE.FINITE_SAMPLE_OP_BOUND` | `Oai069`, `Oai211`, `Oai265` | Located & implemented |
| `chebyshev_spectral_screen` | `LD.CHEBYSHEV_SCREEN` | `P1-Cheb-A`, `VPVNP-Tower-Cut-A` | Located & implemented |
| `relative_sign_cancellation_audit` | `META.RELATIVE_CANCEL` | `P2-Rel-Cancel-ST`, `P2-Intertwiner-A` | Located & implemented |
| `moment_quotient_outlier_screen` | `META.MOMENT_QUOTIENT` | `X-Source-Selector-B`, `X-Moment-Quotient-GS-A` | Located & implemented |
| `seesaw_coloc_power_budget` | `COLOC.SEESAW_POWER` | `P12-Seesaw-ST` | Located & implemented |
| `cutoff_stability_certificate` | `RANKING.CUTOFF_CERT` | `X-Cutoff-B`, `X-Spec-A/ST` | Located & implemented |

## Unlocated Prior References (Explicit Documentary Audit)

In accordance with claim-discipline audits (`T665U`), the following sheet identifiers previously referenced in `enter-core` 0.1.0 comments/citations did not have `.tex` source files located in the `enter.grok.me` snapshot and are explicitly marked **`Not located`** pending upstream archival verification (no mathematical claim relies on unverified external text):

- `Enter-BioInfo-Methods-A` — **Not located** (local companion methods manuscript; not hosted as a separate `enter.grok.me` `.tex` sheet)
- `P2-Segre-NEC-A` — **Not located**
- Standalone `KL-Clamp-A` — **Not located** (superseded in v0.2.0 by located `Enter-FTQC-KL-Clamp-Covering-A`)
- `Oai091`, `Oai101`, `Oai122`, `Oai140`, `Oai219`, `Oai222`, `Oai224`, `Oai234`, `Oai239` — **Not located**

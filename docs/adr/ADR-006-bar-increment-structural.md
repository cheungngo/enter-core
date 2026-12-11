# ADR-006: Structural BAR_INCREMENT = 0 Guarantee

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

`GeneticTier` and `ClinicalEvidence` are disjoint types with no function converting clinical records into a genetic tier promotion (verified structurally in CI; `Oai280/A`, `Oai282/A`). `BAR_INCREMENT: Final[int] = 0` remains for display only.

# ADR-009: Explicit Generator Seeding and SeedSequence Lineage

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Every stochastic function requires an explicit `rng: np.random.Generator` with no default seed. Child streams use `SeedSequence.spawn`, and seed lineage is recorded in `Provenance.seed_lineage`.

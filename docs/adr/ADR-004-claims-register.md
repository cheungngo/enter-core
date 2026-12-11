# ADR-004: Machine-Readable Claims Register as Single Source of Truth

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

`src/enter_core/claims/register.yaml` is the sole authority for public claims. Public functions carry `@claim(id)`. CI fails on missing claims, unbound entries, or `VALIDATED` claims lacking evidence. Both papers' claims tables are generated via `enter claims table`.

# ADR-012: SHA-256 Pinned OBO Ontologies and Explicit Cone Compatibility

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Pinned UBERON/CL/HsapDv OBO subsets are verified by SHA-256 in CI. Biological cone compatibility is governed by `ontology/compat.yaml` (`XVI-01-CONE-A`), not raw enum equality.

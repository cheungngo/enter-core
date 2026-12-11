# ADR-011: Strict Layered Import Architecture

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Six-layer DAG (`types|claims` -> `numerics` -> Layer 2 stats -> Layer 3 spatial/network/cross-ancestry -> `governance|lint` -> `cli`, with `experimental` as a forbidden leaf) enforced by `import-linter` and structural tests.

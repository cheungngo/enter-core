# ADR-007: Fail-Closed Governance by Default

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Strict mode is default. Only `PINNED_MATCH`, or `PENDING_EXTERNAL` for caches never pinned in the lockfile, passes. Missing locks, unknown live checks, removed entries, unlisted directory files, path/symlink escapes, and config drift all fail closed.

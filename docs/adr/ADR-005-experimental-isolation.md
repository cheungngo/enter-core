# ADR-005: Experimental Module Isolation (Enter-Q Typestate Quarantine)

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Functions in `enter_core.experimental` return `ExperimentalResult` (not a subclass of `Result`) and emit `ExperimentalWarning`. Production gates reject `ExperimentalResult` at type and runtime levels, enforced by both `import-linter` and `enter lint`.

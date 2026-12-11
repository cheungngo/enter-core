# ADR-010: Versioned JSON Schemas and Direct Strict Encoder

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Every `Result` carries a versioned schema ID (e.g. `enter_core/acat@1`). `dumps_strict` walks dataclass fields directly without `dataclasses.asdict()` and raises on `NaN` or `Inf`.

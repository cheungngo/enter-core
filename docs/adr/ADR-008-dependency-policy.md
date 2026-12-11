# ADR-008: Minimal Core Dependencies with Optional Extras

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

Core requires only `numpy` and `scipy`. Optional extras: `[governance]` (`pyyaml`, `jsonschema`), `[parquet]` (`pyarrow`), `[spatial]` (`shapely>=2.1`), `[all]`.

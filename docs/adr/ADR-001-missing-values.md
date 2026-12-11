# ADR-001: Reason-Preserving Lifted Missing Values

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

`Lifted[T]` propagates missingness with the union of `MissingReason` inside arithmetic, while truthiness, ordering, equality (`==`), and `float()` raise `TypeError`. Unknown operand types raise (no coercion of strings or `None`). Replaces `cgr_enter.LiftedValue` and `Enter-TWAS.MissingSentinel` (grounded in `Oai290/A`).

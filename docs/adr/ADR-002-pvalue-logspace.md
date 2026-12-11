# ADR-002: Natural Log-Space PValue Representation

- **Status:** Accepted
- **Date:** 2026-12-11

## Decision

`PValue` stores natural log p (`logp <= 0`) with an optional `Tail` enum. Eliminates underflow at `|z| > 38` by construction; extreme tails print as `log10p`.

# `enter-core v1.0.0` Release Criteria

A release of `enter-core` is **READY (GO)** if and only if every gate below passes with zero errors:

1. **Test Suite Parity**: `pytest -v` passes 100% across `tests/unit`, `tests/property`, `tests/structural`, `tests/governance`, `tests/reference`, and `tests/calibration`.
2. **AST Scientific Guardrails**: `python -m enter_core.cli.main lint src/` reports `0 violations`.
3. **Claims Register Integrity**:
   - `python -m enter_core.cli.main claims validate` reports all registered claims valid.
   - `python -m enter_core.cli.main claims collect` verifies 100% of referenced test files and test symbols via AST inspection (`n_missing == 0`).
   - Canonical runtime `src/enter_core/claims/register.json` matches `src/enter_core/claims/register.yaml`.
4. **Experimental Quarantine**: `import-linter` contract blocks `enter_core.experimental` from all 18 production packages.
5. **Non-Transfer Lock**: `BAR_INCREMENT == 0`, `automatic_causal_inference == False`, `automatic_clinical_efficacy == False`.
6. **Release Readiness Artifact**: `python -m enter_core.cli.main release readiness` exits `0` with `"status": "READY"`.

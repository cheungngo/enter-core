# ADR-003: L1000 Connectivity Sign Convention, Estimand Parity, and Pre-Registered Clip

- **Status:** Accepted (Expanded in `enter-core` 0.2.0)
- **Date:** 2026-12-11

## Decision

1. **Canonical Sign Convention:** Negative score = disease reversal (CMap convention). Clip threshold `delta = 2.0` is pre-registered and stored in every result alongside `L1000SignConvention.NEGATIVE_IS_REVERSAL`.
2. **Canonical Estimand (`enter-core`):**
   $$S_{\text{enter-core}}(d, p; \delta) = \frac{1}{m} \sum_{g=1}^m \operatorname{clip}(d_g, -\delta, \delta) \cdot \operatorname{clip}(p_g, -\delta, \delta)$$
3. **Cross-Package Transition & Golden Fixtures (verified in `tests/fixtures/l1000_sign_fixture.json`):**
   - **Fixture A (3 genes, `d = {g1: 2.0, g2: 2.0, g3: 1.0}`, `p = -d`, `delta = 2.0`):**
     - `enter-core` (`NEGATIVE_IS_REVERSAL`, bi-clipped mean dot product): `-3.0`
     - `cgr-enter` (`estimand="sign_collapsed"`, `mean(clip(sign(d) * p, ±delta))`): `-5/3 = -1.6666666666666667`
     - `enter-twas` (`sign_convention="legacy_positive"`, `-dot(clip(d), clip(p)) / (sum(|clip(d)|) * delta)`): `+0.9`
   - **Fixture B (12 genes, `G01..G12`, `d = [1.0, 1.5, 2.0, 2.5, 3.0, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2]`, `p = -d`, `delta = 2.0`):**
     - `enter-core`: `-2.9949999999999997`
     - `cgr-enter` (`sign_collapsed`): `-1.6833333333333333`
     - `enter-twas` (`legacy_positive`): `+0.8896039603960396`
4. **Null Distributions:** Compound null is primary; VIF-corrected gene-sampling null is secondary.

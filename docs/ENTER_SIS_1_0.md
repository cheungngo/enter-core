# ENTER Scientific Interface Standard (`ENTER-SIS 1.0`)

`ENTER-SIS 1.0` defines the stable contract between `enter-core` and downstream scientific applications (`cgr-enter`, `enter-twas`, and independent research pipelines).

## 1. Version & Schema Pinning

- `enter_core.__sis_version__ == "1.0"`
- `enter_core.__result_schema_version__ == "2.0"`
- `enter_core.__missingness_schema_version__ == "1.0"`
- `enter_core.__evidence_schema_version__ == "2.0"`
- `enter_core.__numerical_policy_version__ == "1.0"`

Downstream consumers inspect capabilities programmatically via `get_capabilities()` and assert required methods via `check_capabilities(required)`.

## 2. Missingness Algebra (`v1.0`)

- Every potentially unavailable scalar is represented as `Lifted[T]` with explicit `MissingReason` tags.
- `Lifted` forbids implicit `float()`, `==`, and `<`/`>` comparisons; callers must check `.is_missing` and call `.unwrap()`.
- Aligned vectors and matrices use immutable `LiftedVector` and `LiftedMatrix` with read-only NumPy backing arrays.
- Unobserved LD entries are never zero-filled or identity-padded (`read_plink_ld_matrix` returns compact matrices over `retained_rsids`).

## 3. Result Envelopes & Transitive Provenance (`v2.0`)

- `Result` and `ScientificResult` deep-freeze all nested dicts (`MappingProxyType`), lists (`tuple`), and NumPy arrays (`writeable = False`).
- `Flag.detail` must be a structured mapping (never a bare string).
- `Result.with_upstream(*upstreams)` propagates flags and upstream claim IDs idempotently, transitively, and order-invariantly.
- `dumps_strict()` enforces deterministic strict JSON rejecting `NaN` and `±Inf`.

## 4. Non-Transfer & Scope Separation (`BAR_INCREMENT = 0`)

- `GeneticEvidence` separates association, fine-mapping, colocalization, replication, domain compatibility, and statistical validity as orthogonal `GateOutcome` axes.
- Computational perturbation reversal carries explicit `analysis_scope = "COMPUTATIONAL_SIGNATURE"` with `clinical_efficacy_established = False` and `clinical_safety_established = False`.
- `enter_core.experimental` is strictly isolated from all production modules and may never gate evidentiary promotion.

"""Calibration and mathematical mutation tests for enter_core v1.0.0."""

from __future__ import annotations

import math

import numpy as np

from enter_core.coloc.hyprcoloc import compute_pairwise_coloc_pph4
from enter_core.combine.acat import acat
from enter_core.cross_ancestry.subspace import EntropyNormalization, normalized_fragmentation_entropy
from enter_core.meta.residualize import residualize_confounder_signature
from enter_core.types.pvalue import PValue


def test_acat_null_type1_error_calibration_with_mc_se() -> None:
    """Monte Carlo null calibration of ACAT at alpha=0.05 with MC standard error accounting."""
    rng = np.random.default_rng(202601)
    n_rep = 400
    alpha = 0.05
    n_reject = 0
    n_failed = 0
    for _ in range(n_rep):
        pvals = [PValue.from_p(float(u)) for u in rng.uniform(1e-6, 1.0 - 1e-6, size=5)]
        res = acat(pvals)
        p_comb = math.exp(res.value.pvalue.logp)
        if not math.isfinite(p_comb):
            n_failed += 1
        elif p_comb <= alpha:
            n_reject += 1
    assert n_failed == 0
    emp_rate = n_reject / n_rep
    mc_se = math.sqrt(alpha * (1.0 - alpha) / n_rep)
    assert abs(emp_rate - alpha) <= 4.0 * mc_se


def test_coloc_bayesian_posterior_separation_calibration() -> None:
    """Shared causal variant loci must have much higher PP.H4 than distinct causal variant loci."""
    rng = np.random.default_rng(202602)
    shared_pps = []
    distinct_pps = []
    se = np.full(30, 0.1)
    for _ in range(25):
        b1 = rng.normal(0.0, 0.1, size=30)
        b2 = rng.normal(0.0, 0.1, size=30)
        b1[5] = 0.6
        b2[5] = 0.6
        shared_pps.append(compute_pairwise_coloc_pph4(b1, se, b2, se))

        b3 = rng.normal(0.0, 0.1, size=30)
        b4 = rng.normal(0.0, 0.1, size=30)
        b3[5] = 0.6
        b4[20] = 0.6
        distinct_pps.append(compute_pairwise_coloc_pph4(b3, se, b4, se))

    assert float(np.mean(shared_pps)) > 0.90
    assert float(np.mean(distinct_pps)) < 0.05


def test_mutation_huber_sqrt_w_differs_from_buggy_w_weighting() -> None:
    """Mathematical mutation guard: prove sqrt(w) IRLS differs materially from buggy w-weighting."""
    rng = np.random.default_rng(909)
    n = 50
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(0.0, 0.2, size=n)
    x[:5] = 3.0
    y[:5] = 1.0 + 2.0 * x[:5] + 12.0

    z_map = {f"g{i}": float(y[i]) for i in range(n)}
    c_map = {f"g{i}": float(x[i]) for i in range(n)}
    res = residualize_confounder_signature(z_map, c_map, robust=True, n_boot=10, rng=np.random.default_rng(4))
    assert res.fit is not None
    slope_correct = float(res.fit.coefficients[1])

    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(25):
        r = y - X @ beta
        mad = float(np.median(np.abs(r - np.median(r))))
        scale = max(1.4826 * mad, 1e-8)
        delta = 1.345 * scale
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
        beta = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    slope_buggy = float(beta[1])
    assert abs(slope_correct - slope_buggy) > 1e-3


def test_mutation_entropy_normalization_modes_distinct() -> None:
    sv = np.array([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    h_full = normalized_fragmentation_entropy(sv, normalization=EntropyNormalization.FULL_DIMENSION)
    h_pos = normalized_fragmentation_entropy(sv, normalization=EntropyNormalization.POSITIVE_SUPPORT)
    assert math.isclose(h_pos.unwrap(), 1.0, abs_tol=1e-12)
    assert h_full.unwrap() < 0.5

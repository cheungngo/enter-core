"""Independent numerical reference oracles for enter_core v1.0.0."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from enter_core.coloc.hyprcoloc import compute_pairwise_coloc_pph4
from enter_core.meta.residualize import residualize_confounder_signature
from enter_core.numerics.logspace import (
    log1mexp,
    log_probability_ratio,
    logaddexp,
    logdiffexp,
    logmeanexp,
    logp_to_z,
    signed_logsumexp,
    two_sided_logp,
)
from enter_core.numerics.solvers import solve_linear_system


def test_logspace_primitives_exact_identities() -> None:
    assert math.isclose(logaddexp(0.0, 0.0), math.log(2.0), rel_tol=1e-14)
    assert math.isclose(logdiffexp(math.log(5.0), math.log(2.0)), math.log(3.0), rel_tol=1e-14)
    assert logdiffexp(-10.0, -10.0) == -math.inf
    with pytest.raises(ValueError):
        logdiffexp(-5.0, -4.0)

    for x in (-1e-12, -1e-4, -0.5, -math.log(2.0), -1.0, -20.0):
        expected = math.log(-math.expm1(x)) if x > -math.log(2.0) else math.log1p(-math.exp(x))
        assert math.isclose(log1mexp(x), expected, rel_tol=1e-13, abs_tol=1e-15)

    assert math.isclose(logmeanexp([0.0, 0.0, 0.0]), 0.0, abs_tol=1e-14)

    lmag, sign = signed_logsumexp([math.log(10.0), math.log(3.0)], [1.0, -1.0])
    assert sign == 1
    assert math.isclose(math.exp(lmag), 7.0, rel_tol=1e-13)

    for z in (0.5, 2.0, 5.0, 15.0, 35.0, 50.0):
        lp = two_sided_logp(z)
        assert math.isfinite(lp) and lp < 0.0
        z_rec = logp_to_z(lp, two_sided=True)
        assert math.isclose(z_rec, z, rel_tol=1e-6)
        if z <= 8.0:
            lp_scipy = math.log(2.0) + float(stats.norm.logsf(z))
            assert math.isclose(lp, lp_scipy, rel_tol=1e-12)

    assert math.isclose(log_probability_ratio(-2.0, -5.0), 3.0, abs_tol=1e-15)


def test_linear_solver_hierarchy_cholesky_qr_svd_and_ill_conditioned() -> None:
    A_spd = np.array([[5.0, 2.0, 0.5], [2.0, 4.0, 1.0], [0.5, 1.0, 3.0]])
    b = np.array([1.0, -2.0, 3.0])
    s_chol = solve_linear_system(A_spd, b, symmetric_pd=True)
    assert s_chol.solver == "cholesky"
    assert s_chol.rank == 3
    assert s_chol.backward_error.unwrap() < 1e-14

    A_ns = np.array([[2.0, 1.0], [0.0, 3.0]])
    s_qr = solve_linear_system(A_ns, np.array([3.0, 6.0]))
    assert s_qr.solver == "qr"
    assert np.allclose(s_qr.solution, [0.5, 2.0])

    A_sing = np.array([[1.0, 1.0], [1.0, 1.0]])
    s_svd = solve_linear_system(A_sing, np.array([2.0, 2.0]))
    assert s_svd.solver == "svd"
    assert s_svd.rank == 1
    assert np.allclose(s_svd.solution, [1.0, 1.0])


def test_huber_irls_independent_fixed_weight_wls_oracle() -> None:
    rng = np.random.default_rng(707)
    n = 60
    x = rng.normal(size=n)
    y = -0.3 + 2.2 * x + rng.normal(0.0, 0.3, size=n)
    y[5] += 20.0
    z_map = {f"g{i}": float(y[i]) for i in range(n)}
    c_map = {f"g{i}": float(x[i]) for i in range(n)}
    res = residualize_confounder_signature(z_map, c_map, robust=True, n_boot=20, rng=np.random.default_rng(11))
    rr = res.fit
    assert rr is not None
    resid = y - (rr.coefficients[0] + rr.coefficients[1] * x)
    delta = 1.345 * rr.scale.unwrap()
    w = np.where(np.abs(resid) <= delta, 1.0, delta / np.maximum(np.abs(resid), 1e-12))
    X = np.column_stack([np.ones(n), x])
    beta_wls = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    assert np.allclose([rr.coefficients[0], rr.coefficients[1]], beta_wls, atol=1e-6)


def test_pairwise_coloc_extreme_z_no_overflow_or_nan() -> None:
    se = np.full(50, 0.1)
    b1 = np.zeros(50)
    b2 = np.zeros(50)
    b1[10] = 4.5
    b2[10] = 4.2
    pp = compute_pairwise_coloc_pph4(b1, se, b2, se)
    assert math.isfinite(pp)
    assert 0.999 < pp <= 1.0

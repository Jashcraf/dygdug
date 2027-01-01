"""Unit tests for dygdug.optimizers.linprog_simplex (dense bounded dual simplex).

CPU-only and fast; each case cross-checks against scipy's HiGHS.
"""

import numpy as truenp
import pytest
import scipy.optimize

from dygdug.optimizers import linprog_interior, linprog_simplex


def _random_feasible_lp(rng, m, n, c=None):
    A = rng.standard_normal((m, n))
    b = A @ rng.uniform(0.2, 0.8, n) + rng.uniform(0.1, 1.0, m)
    if c is None:
        c = rng.standard_normal(n)
    return c, A, b


def _highs(c, A, b, l=0.0, u=1.0):
    n = A.shape[1]
    bounds = truenp.column_stack([truenp.broadcast_to(l, n), truenp.broadcast_to(u, n)])
    ref = scipy.optimize.linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    assert ref.status == 0
    return ref


def _fractional(x, l=0.0, u=1.0, eps=1e-9):
    return int(truenp.sum((x > truenp.asarray(l) + eps) & (x < truenp.asarray(u) - eps)))


@pytest.mark.parametrize(
    "seed,m,n", [(0, 30, 120), (1, 80, 50), (2, 5, 200), (3, 300, 300), (4, 150, 1200)]
)
def test_matches_highs_on_random_lps(seed, m, n):
    rng = truenp.random.default_rng(seed)
    c, A, b = _random_feasible_lp(rng, m, n)
    ref = _highs(c, A, b)
    res = linprog_simplex(c, A, b)
    assert res.status == 0, res.message
    assert abs(res.fun - ref.fun) <= 1e-9 * (1 + abs(ref.fun))
    assert res.primal_residual < 1e-9
    assert res.dual_residual < 1e-9
    assert abs(res.duality_gap) < 1e-8 * (1 + abs(ref.fun))
    assert bool(truenp.all((res.x >= 0) & (res.x <= 1)))


def test_vertex_has_at_most_m_fractional_entries():
    rng = truenp.random.default_rng(5)
    m, n = 40, 400
    c, A, b = _random_feasible_lp(rng, m, n, c=-truenp.ones(n))
    res = linprog_simplex(c, A, b)
    ipm = linprog_interior(c, A, b, tol=1e-10)
    assert res.status == 0
    assert _fractional(res.x) <= m
    assert abs(res.fun - ipm.fun) <= 1e-8 * abs(res.fun)


def test_general_box():
    rng = truenp.random.default_rng(6)
    m, n = 25, 60
    c, A, b = _random_feasible_lp(rng, m, n)
    l = rng.uniform(-2, 0.1, n)
    u = rng.uniform(0.9, 3, n)
    ref = _highs(c, A, b, l, u)
    res = linprog_simplex(c, A, b, lower_bounds=l, upper_bounds=u)
    assert res.status == 0
    assert abs(res.fun - ref.fun) <= 1e-9 * (1 + abs(ref.fun))
    assert bool(truenp.all((res.x >= l) & (res.x <= u)))


def test_degenerate_duplicate_rows():
    rng = truenp.random.default_rng(7)
    A = truenp.repeat(rng.standard_normal((10, 60)), 5, axis=0)
    b = truenp.repeat(rng.uniform(0.5, 1, 10), 5)
    c = -truenp.ones(60)
    ref = _highs(c, A, b)
    res = linprog_simplex(c, A, b)
    assert res.status == 0
    assert abs(res.fun - ref.fun) <= 1e-9 * abs(ref.fun)


def test_trivial_optimum_needs_no_pivots():
    # Every bound-optimal point is feasible: the starting basis is optimal.
    A = truenp.ones((3, 5))
    b = truenp.full(3, 10.0)
    res = linprog_simplex(-truenp.ones(5), A, b)
    assert res.status == 0 and res.iterations == 0
    truenp.testing.assert_array_equal(res.x, truenp.ones(5))


def test_infeasible_detected():
    res = linprog_simplex(truenp.ones(4), truenp.ones((1, 4)), truenp.array([-1.0]))
    assert res.status == 2


def test_iteration_limit():
    rng = truenp.random.default_rng(8)
    c, A, b = _random_feasible_lp(rng, 60, 120)
    res = linprog_simplex(c, A, b, max_iter=3)
    assert res.status == 1 and res.iterations == 3


def test_refactor_frequency_does_not_change_answer():
    rng = truenp.random.default_rng(9)
    c, A, b = _random_feasible_lp(rng, 120, 300)
    r1 = linprog_simplex(c, A, b, refactor_every=5)
    r2 = linprog_simplex(c, A, b, refactor_every=1000)
    assert r1.status == 0 and r2.status == 0
    assert abs(r1.fun - r2.fun) <= 1e-10 * (1 + abs(r1.fun))


def test_input_validation():
    with pytest.raises(ValueError, match="shape mismatch"):
        linprog_simplex(truenp.ones(3), truenp.ones((2, 4)), truenp.ones(2))
    with pytest.raises(ValueError, match="finite"):
        linprog_simplex(truenp.ones(2), truenp.ones((1, 2)), truenp.ones(1),
                        upper_bounds=truenp.inf)
    with pytest.raises(ValueError, match="exceed"):
        linprog_simplex(truenp.ones(2), truenp.ones((1, 2)), truenp.ones(1),
                        lower_bounds=1.0, upper_bounds=1.0)

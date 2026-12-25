"""The reduced system must solve the full LP's regularized Newton equations."""

import sys
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from stevfns.backends._interior import (
    Estimate,
    _continue_estimate,
    _Direction,
    _refine_pair,
    _refine_point,
    _Step,
    estimate,
)
from stevfns.backends._newton import NewtonSystem, _external_order

FACTORIZATIONS = [
    "superlu",
    pytest.param(
        "pardiso",
        marks=pytest.mark.skipif(find_spec("pydiso") is None, reason="Optional PARDISO"),
    ),
]


def check_directions(a, free, equality, factorization):
    system = NewtonSystem(csr_matrix(a), free, equality, factorization)
    m, n = a.shape
    random = np.random.default_rng(123)
    for _ in range(3):
        d = np.where(free, 0, random.uniform(0.1, 2.0, n))
        s = np.where(equality, 0, random.uniform(0.1, 2.0, m))
        reg = 1e-3
        system.factor(d, s, reg)
        for _ in range(2):
            p = random.normal(size=n)
            q = random.normal(size=m)
            dx, dw = system.solve(p, q)
            np.testing.assert_allclose((d + reg) * dx + a.T @ dw, p, atol=1e-9)
            np.testing.assert_allclose(a @ dx - (s + reg) * dw, q, atol=1e-9)
    return system


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_eliminate_one_limit_per_short_column_with_signed_coefficients(factorization):
    matrix = np.array(
        [
            [2.0, 0, 0, -3],
            [-1.0, 0, 0, 2],  # a second limit on the same dispatch
            [0, -5, 0, 1],
            [0, 0, 2, -2],  # equality, never a candidate for elimination
            [1, 2, -3, 0],
            [0, 0, 0, 1],
        ]
    )
    free = np.array([False, False, False, True])
    eq = np.array([False, False, False, True, True, False])
    reduced = check_directions(matrix, free, eq, factorization)
    assert reduced.size == 5
    np.testing.assert_array_equal(reduced.pairs, [0, 2])


@pytest.mark.parametrize("unrestricted", [True, False])
@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_unpaired_columns_and_equality_rows(unrestricted, factorization):
    a = np.array([[1.0, 3], [-2, 1]])
    check_directions(a, np.full(2, unrestricted), np.ones(2, dtype=bool), factorization)


@pytest.mark.parametrize("hide_metis", [False, True])
@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_sparse_ordering_retains_dense_columns_and_structural_zeros(
    factorization, hide_metis, monkeypatch
):
    if hide_metis:
        monkeypatch.setitem(sys.modules, "pymetis", None)
    n = 80
    a = np.block(
        [
            [np.eye(n), -np.ones((n, 1))],
            [np.eye(n) - np.roll(np.eye(n), 1, axis=0), np.zeros((n, 1))],
            [np.eye(n), np.zeros((n, 1))],
        ]
    )
    system = check_directions(a, np.zeros(n + 1, bool), np.zeros(3 * n, bool), factorization)
    assert system.size == 2 * n + 1
    if factorization == "pardiso" and hide_metis:
        assert system.ordering.pardiso.native_ordering


def test_high_degree_variables_follow_local_blocks_without_splitting_ties():
    pytest.importorskip("pymetis")
    a = np.eye(200)
    # Two common hubs and a collection of equally connected vertices.
    # Only the two hubs fit strictly above the degree cutoff.
    a[:2, :] = a[:, :2] = 1
    a[2:22, 2:22] = 1
    order = _external_order(csr_matrix(a).tocsc(), "pardiso")
    np.testing.assert_array_equal(np.sort(order), np.arange(200))
    assert set(order[-2:]) == {0, 1}


def test_ordering_without_pymetis_preserves_isolated_rows(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymetis", None)
    n = 140
    system = check_directions(np.zeros((n, 2)), np.zeros(2, bool), np.zeros(n, bool), "superlu")
    np.testing.assert_array_equal(np.sort(system.ordering.order), np.arange(n))


def test_interior_estimate_separates_active_and_unused_capacity():
    # Minimize x + 3y subject to x+y >= 2, x <= 4. Optimal x=2, y=0.
    a = csr_matrix([[-1.0, -1.0], [1.0, 0.0]])
    hint = estimate(
        a, np.array([-2.0, 4.0]), np.array([1.0, 3.0]), np.zeros(2, bool), np.zeros(2, bool)
    )
    assert hint is not None
    assert hint.variables[0] > hint.variables[1]
    assert hint.slacks[0] < hint.slacks[1]


def test_extension_uses_block_minima_and_respects_the_hard_limit():
    # A single poor iteration does not erase recent progress. If the next
    # block fails to improve, stop even if the most recent step looks good.
    history = [4.0] * 128 + [1.0] * 31 + [10.0]
    assert _continue_estimate(history)
    assert not _continue_estimate(history + [0.9] * 32)
    assert not _continue_estimate([2.0] * 288 + [0.1] * 32)
    plateau = [1.0] * 160
    assert _continue_estimate(plateau, 96)
    assert not _continue_estimate(plateau, 95)
    assert not _continue_estimate(plateau * 2, 300)


@pytest.mark.parametrize("decay", [0.0, 0.035])
def test_only_a_progressing_estimate_gets_extra_steps(monkeypatch, decay):
    # On this zero LP the residual is controlled by z and s. Shrink both
    # slowly enough that the first usable estimate is beyond 160 iterations.
    calls = 0

    def slow_step(self, gap, count):
        nonlocal calls
        calls += 1
        zero = np.zeros(1)
        return _Direction(zero, zero, -decay * self.z, -decay * self.s, 1.0, 1.0)

    monkeypatch.setattr(_Step, "correct", slow_step)
    mask = np.zeros(1, bool)
    hint = estimate(csr_matrix((1, 1)), np.zeros(1), np.zeros(1), mask, mask)
    if decay:
        assert hint is not None
        assert 160 <= hint.iterations < 320
    else:
        assert hint is None
        assert calls < 160


@pytest.mark.parametrize("recover", [True, False])
def test_close_barrier_can_recover_after_a_short_plateau(monkeypatch, recover):
    calls = 0

    def plateau(self, gap, count):
        nonlocal calls
        calls += 1
        target = 1e-10 if calls == 10 and recover else 6e-8
        dz, ds = (target - self.z) / 0.995, (target - self.s) / 0.995
        return _Direction(np.zeros(1), np.zeros(1), dz, ds, 1.0, 1.0)

    monkeypatch.setattr(
        "stevfns.backends._interior.NewtonSystem",
        lambda a, f, e, backend: NewtonSystem(a, f, e, "superlu"),
    )
    monkeypatch.setattr(_Step, "correct", plateau)
    monkeypatch.setattr(
        "stevfns.backends._interior._equilibrate",
        lambda a, b, c: (a, b, c, np.ones(1), np.ones(1)),
    )
    mask = np.zeros(1, dtype=bool)
    hint = estimate(csr_matrix((1, 1)), np.zeros(1), np.zeros(1), mask, mask, "pardiso")
    assert hint is not None
    if recover:
        assert calls == hint.iterations == 10
    else:
        # A stagnant estimate has a hard cap. The gap may round down
        # slightly after the first step, moving the best point once.
        assert calls == hint.iterations + 13
        assert calls <= 15


@pytest.mark.parametrize("factorization", ["superlu", "pardiso"])
def test_refine_when_the_gap_understates_the_error(monkeypatch, factorization):
    # Isolate the estimator policy from the numerical library. A free
    # variable and an equality multiplier are deliberately negative.
    factors = []

    class System:
        size = 4

        def __init__(self, *args):
            pass

        def factor(self, d, q, regularization, pivot=0.0, *, refine=False):
            factors.append((d + regularization, q + regularization, refine))

        def solve(self, *args):
            return np.zeros(2), np.zeros(2)

    def stalled_step(self, gap, count):
        if len(factors) == 2:
            # Small complementarity, but the feasibility residual still
            # keeps the merit well above the desired accuracy.
            return _Direction(
                np.array([3.4, -80.0]) / 0.995,
                np.array([1.4, -160.0]) / 0.995,
                np.array([1e-4 - 0.6, 0.0]) / 0.995,
                np.array([1e-4 - 0.6, 0.0]) / 0.995,
                1.0,
                1.0,
            )
        return _Direction(*(np.zeros(2) for _ in range(4)), 1.0, 1.0)

    monkeypatch.setattr("stevfns.backends._interior.NewtonSystem", System)
    monkeypatch.setattr(_Step, "correct", stalled_step)
    mask = np.array([False, True])
    hint = estimate(csr_matrix((2, 2)), np.zeros(2), np.zeros(2), mask, mask, factorization)
    assert hint is not None
    assert hint.iterations == 1
    d, q, refine = factors[2]
    assert not factors[0][2]
    assert refine == (factorization == "pardiso")
    # Subtract initialization, the first step and the step at the best point.
    extra_steps = len(factors) - 3
    if factorization == "pardiso":
        np.testing.assert_allclose(d, [1e-4 / 4 + 1e-9, 1e-9 / 8], rtol=1e-10, atol=0)
        np.testing.assert_allclose(q, [1e-4 / 2 + 1e-9, 1e-9 / 16], rtol=1e-10, atol=0)
        assert extra_steps == 64
    else:
        np.testing.assert_allclose(d, [1e-4 / 4 + 1e-9, 1e-9], rtol=1e-10, atol=0)
        np.testing.assert_allclose(q, [1e-4 / 2 + 1e-9, 1e-9], rtol=1e-10, atol=0)
        assert extra_steps == 6


def test_refine_a_small_gap_before_signed_residuals_grow(monkeypatch):
    # Start above the refinement window, then make the primal and dual
    # residuals zero while complementarity is small but still significant.
    refined = []

    class System:
        size = 4

        def __init__(self, *args):
            pass

        def factor(self, *args, refine=False):
            refined.append(refine)

        def solve(self, *args):
            return np.zeros(2), np.zeros(2)

    def near(self, gap, count):
        if len(refined) > 2:
            np.testing.assert_allclose(self.rd, 0, atol=1e-14)
            np.testing.assert_allclose(self.rp, 0, atol=1e-14)
            raise RuntimeError("Stop after the first refined factor")
        delta = np.full(2, (0.02 - 0.6) / 0.995)
        return _Direction(np.zeros(2), np.zeros(2), delta, delta, 1.0, 1.0)

    monkeypatch.setattr("stevfns.backends._interior.NewtonSystem", System)
    monkeypatch.setattr(
        "stevfns.backends._interior._equilibrate",
        lambda a, b, c: (a, b, c, np.ones(2), np.ones(2)),
    )
    monkeypatch.setattr(_Step, "correct", near)
    mask = np.zeros(2, dtype=bool)
    v = np.full(2, 0.02)
    hint = estimate(csr_matrix((2, 2)), v, v, mask, mask, "pardiso")
    assert hint is not None
    assert hint.iterations == 1
    assert refined == [False, False, True]


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("drift", [1e-8, 4e-8])
def test_late_estimate_uses_absolute_cost_impact_and_keeps_zero_price_errors(
    monkeypatch, fail, drift
):
    # Free decisions with cancelling cost contributions can make both
    # signed gaps small. Another residual has no effect on the objective.
    calls = 0

    class System:
        size = 8

        def __init__(self, *args):
            pass

        def factor(self, *args, **kwargs):
            pass

        def solve(self, *args):
            return np.zeros(4), np.zeros(4)

    def near(self, gap, count):
        nonlocal calls
        # At step 1 the hidden absolute cost is 2e-6. Improving this
        # to zero is worth a larger residual on the last row.
        # At step 3 that residual rises again.
        moves = [(100, drift, 1e-9), (-100, drift, 1e-9), (0, drift, 5e-10)]
        if calls == len(moves):
            raise RuntimeError("Stop after checking three candidates")
        dx, dx_last, target = moves[calls]
        calls += 1
        return _Direction(
            np.array([0.0, dx, -dx, dx_last]) / 0.995,
            np.zeros(4),
            np.array([target - self.z[0], 0, 0, 0]) / 0.995,
            np.zeros(4),
            1.0,
            1.0,
        )

    monkeypatch.setattr("stevfns.backends._interior.NewtonSystem", System)
    monkeypatch.setattr(
        "stevfns.backends._interior._equilibrate",
        lambda a, b, c: (a, b, c, np.ones(4), np.ones(4)),
    )
    monkeypatch.setattr(_Step, "correct", near)
    extra = np.array([0.6, 0.0, 0.0, 0.0])
    with (
        patch(
            "stevfns.backends._interior._refine_point",
            side_effect=RuntimeError if fail else None,
            return_value=extra,
        ) as refine,
        patch("stevfns.backends._interior._refine_pair", side_effect=RuntimeError) as predict,
    ):
        hint = estimate(
            csr_matrix(np.diag([0.0, 0.0, 0.0, 1.0])),
            np.zeros(4),
            np.array([0.0, 1e-8, 1e-8, 0.0]),
            np.array([False, True, True, True]),
            np.ones(4, dtype=bool),
            "pardiso",
        )
    refine.assert_called_once()
    assert predict.call_count == int(drift == 4e-8)
    assert hint is not None
    assert hint.iterations == 2
    assert hint.refined_point is (None if fail else extra)
    assert hint.refined_pair is None
    np.testing.assert_allclose(hint.point, [0.6, 0, 0, 2 * drift], atol=1e-14)


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_feasibility_step_restores_original_units_and_keeps_estimate(factorization):
    # The first row is an equality with an unrestricted decision and
    # a negative price. The inequality has a slack of 2 in scaled units.
    a = csr_matrix([[2.0, 1.0], [0.0, 4.0]])
    b = np.array([-2.0, 5.0])
    free, equality = np.array([True, False]), np.array([True, False])
    rs, cs = np.array([0.5, 2.0]), np.array([4.0, 0.25])
    scaled = csr_matrix(a.toarray() * rs[:, None] * cs)
    system = NewtonSystem(scaled, free, equality, factorization)
    x, w = np.array([-1.5 + 1e-5, 1.0]), np.array([-2.0, 0.5])
    hint = Estimate(np.array([-1.0, 4.0]), np.array([0.0, 8.0]), 1, 2, w, x)
    candidate = _refine_point(hint, system, a, b, free, equality, rs, cs)
    assert candidate is not None
    assert abs((a @ candidate - b)[0]) < 3e-8
    assert 0 <= candidate[1] <= 1.25
    np.testing.assert_array_equal(hint.point, [-1.5 + 1e-5, 1.0])
    np.testing.assert_array_equal(hint.prices, [-2.0, 0.5])


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_joint_prediction_reduces_the_gap_in_original_units(factorization):
    a = csr_matrix([[2.0, 0.0], [0.0, -4.0]])
    b, c = np.array([-2.0, -8.0]), np.array([2.0, 4.0])
    free, equality = np.array([True, False]), np.array([True, False])
    rs, cs = np.array([0.5, 2.0]), np.array([4.0, 0.25])
    system = NewtonSystem(
        csr_matrix(a.toarray() * rs[:, None] * cs), free, equality, factorization
    )
    x, w = np.array([-1.0 + 1e-6, 2.0 + 2e-6]), np.array([-1.0 + 1e-6, 1.0 - 1e-6])
    hint = Estimate(np.array([-1.0, 8e6]), np.array([0.0, 3.2e-5]), 1, 2, w, x)
    pair = _refine_pair(hint, system, a, b, c, free, equality, rs, cs)
    assert pair is not None
    point, prices = pair
    np.testing.assert_allclose(point, [-1.0, 2.0], rtol=0, atol=2e-8)
    np.testing.assert_allclose(prices, [-1.0, 1.0], rtol=0, atol=1e-8)
    assert abs(c @ point + b @ prices) < 0.02 * abs(c @ x + b @ w)
    np.testing.assert_array_equal(x, [-1.0 + 1e-6, 2.0 + 2e-6])
    np.testing.assert_array_equal(w, [-1.0 + 1e-6, 1.0 - 1e-6])
    missing = Estimate(np.ones(2), np.ones(2), 0, 2)
    assert _refine_pair(missing, system, a, b, c, free, equality, rs, cs) is None


def test_feasibility_step_rejects_worse_price_impact_and_skips_feasible_points():
    a = csr_matrix(np.eye(2))
    mask, units = np.ones(2, dtype=bool), np.ones(2)
    system = NewtonSystem(a, mask, mask)
    hint = Estimate(units, np.zeros(2), 1, 2, np.array([0.0, 1.0]), units)
    with (
        patch.object(system, "factor") as factor,
        patch.object(system, "solve", return_value=(np.array([1e-5, 1e-7]), np.zeros(2))),
    ):
        assert _refine_point(hint, system, a, units, mask, mask, units, units) is None
        factor.assert_not_called()
        b = np.array([1 + 1e-5, 1.0])
        assert _refine_point(hint, system, a, b, mask, mask, units, units) is None
        factor.assert_called_once()


def test_refinement_limits_scaling_but_solves_the_same_newton_equations():
    pytest.importorskip("pydiso")
    a = csr_matrix([[1.0, -2.0], [3.0, 0.0]])
    mask = np.ones(2, dtype=bool)
    system = NewtonSystem(a, mask, mask, "pardiso")
    d, s = np.array([1e-12, 1e-10]), np.array([1e-10, 1e-12])
    p, q = np.array([-1.0, 5.0]), np.array([3.0, 2.0])
    system.factor(d, s, 1e-9)
    engine = system.lu.engine
    system.factor(d, s, 0.0, refine=True)
    assert system.lu.engine is engine
    np.testing.assert_array_equal(system.lu.scale, np.full(4, 10.0))
    dx, dw = system.solve(p, q)
    np.testing.assert_allclose(d * dx + a.T @ dw, p, rtol=1e-12)
    np.testing.assert_allclose(a @ dx - s * dw, q, rtol=1e-12)


def test_pardiso_import_is_optional_and_local_to_its_factorization():
    matrix = csr_matrix([[2.0]])
    mask = np.zeros(1, dtype=bool)
    with patch("stevfns.backends._newton.import_module", side_effect=ImportError) as load:
        NewtonSystem(matrix, mask, mask)
        load.assert_not_called()
        with pytest.raises(ImportError, match=r"stevfns\[pardiso\]"):
            NewtonSystem(matrix, mask, mask, "pardiso")
        load.assert_called_once_with("pydiso.mkl_solver")

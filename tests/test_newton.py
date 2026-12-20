"""The reduced system must solve the full LP's regularized Newton equations."""

from importlib.util import find_spec

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from stevfns.backends._interior import estimate
from stevfns.backends._newton import NewtonSystem


def check_directions(a, free, equality):
    system = NewtonSystem(csr_matrix(a), free, equality)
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


def test_eliminate_one_limit_per_short_column_with_signed_coefficients():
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
    reduced = check_directions(matrix, free, eq)
    assert reduced.size == 5
    np.testing.assert_array_equal(reduced.pairs, [0, 2])


@pytest.mark.parametrize("unrestricted", [True, False])
def test_unpaired_columns_and_equality_rows(unrestricted):
    a = np.array([[1.0, 3], [-2, 1]])
    check_directions(a, np.full(2, unrestricted), np.ones(2, dtype=bool))


@pytest.mark.skipif(find_spec("pymetis") is None, reason="Optional nested dissection")
def test_sparse_ordering_retains_dense_columns_and_structural_zeros():
    n = 80
    a = np.block(
        [
            [np.eye(n), -np.ones((n, 1))],
            [np.eye(n) - np.roll(np.eye(n), 1, axis=0), np.zeros((n, 1))],
            [np.eye(n), np.zeros((n, 1))],
        ]
    )
    system = check_directions(a, np.zeros(n + 1, bool), np.zeros(3 * n, bool))
    assert system.size == 2 * n + 1


def test_interior_estimate_separates_active_and_unused_capacity():
    # Minimize x + 3y subject to x+y >= 2, x <= 4. Optimal x=2, y=0.
    a = csr_matrix([[-1.0, -1.0], [1.0, 0.0]])
    hint = estimate(
        a, np.array([-2.0, 4.0]), np.array([1.0, 3.0]), np.zeros(2, bool), np.zeros(2, bool)
    )
    assert hint is not None
    assert hint.variables[0] > hint.variables[1]
    assert hint.slacks[0] < hint.slacks[1]

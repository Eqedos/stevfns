"""Sparse affine translation shared by CPU solver adapters."""

from __future__ import annotations

import math
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from stevfns.expressions import Call, Constant, Expr, State
from stevfns.model import Model, Ref, Row
from stevfns.solution import UnsupportedModelError, check_fixed_row

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


def _accumulate(
    rule: Expr,
    scale: float,
    coefficients: MutableMapping[int, float],
    column: Callable[[State], int] | None = None,
) -> float:
    """Accumulate affine terms, optionally indexing a single occurrence's states."""
    if isinstance(rule, Constant):
        return scale * rule.value
    if isinstance(rule, Ref):
        coefficients[rule.index] = coefficients.get(rule.index, 0.0) + scale
        return 0.0
    if column is not None and isinstance(rule, State):
        index = column(rule)
        coefficients[index] = coefficients.get(index, 0.0) + scale
        return 0.0
    if isinstance(rule, Call):
        if rule.op == "add":
            left, right = rule.args
            return math.fsum(
                (
                    _accumulate(left, scale, coefficients, column),
                    _accumulate(right, scale, coefficients, column),
                )
            )
        if rule.op == "mul":
            left, right = rule.args
            if isinstance(left, Constant):
                return _accumulate(right, scale * left.value, coefficients, column)
            if isinstance(right, Constant):
                return _accumulate(left, scale * right.value, coefficients, column)
    raise UnsupportedModelError("Linear backends require affine rules. Try CVXPYBackend.")


def objective_vector(model: Model) -> NDArray[np.float64]:
    coefficients: dict[int, float] = {}
    for key, rule in model.costs.items():
        _accumulate(rule, model.probabilities[key[0]], coefficients)
    return np.array([coefficients.get(i, 0.0) for i in range(len(model.variables))])


def row_data(row: Row) -> tuple[dict[int, float], float]:
    coefficients: dict[int, float] = {}
    rhs = -math.fsum(_accumulate(term, 1.0, coefficients) for term in row.terms)
    # Each reference gets a key even when its coefficients cancel. This
    # detects fixed rows without walking every expression a second time.
    if not coefficients:
        check_fixed_row(row)
    return coefficients, rhs


@dataclass
class LinearProgram:
    cost: NDArray[np.float64]
    matrix: csr_matrix
    rhs: NDArray[np.float64]
    equalities: list[int]
    inequalities: list[int]
    bounds: NDArray[np.float64]
    integer: list[int] | None


def assemble(model: Model) -> LinearProgram:
    """Keep all rows and columns in their original order."""
    from scipy.sparse import csr_matrix

    cost = objective_vector(model)
    data: list[float] = []
    indices: list[int] = []
    indptr = [0]
    equalities: list[int] = []
    inequalities: list[int] = []
    rhs = np.empty(len(model.rows))
    for i, row in enumerate(model.rows):
        coefficients, rhs[i] = row_data(row)
        indices.extend(coefficients)
        data.extend(coefficients.values())
        indptr.append(len(data))
        (equalities if row.kind == "conserve" else inequalities).append(i)

    matrix = csr_matrix((data, indices, indptr), shape=(len(model.rows), len(cost)))
    states = [var.state for var in model.variables]
    # Build dense bounds by column. A tuple per variable can trigger
    # expensive collection of the whole expanded graph during assembly.
    bounds = np.column_stack(
        ([state.lower for state in states], [state.upper for state in states])
    )
    integer = None
    if any(state.kind != "continuous" for state in states):
        integer = [int(state.kind != "continuous") for state in states]
    return LinearProgram(cost, matrix, rhs, equalities, inequalities, bounds, integer)

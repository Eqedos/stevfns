"""Direct sparse LP and MILP translation for SciPy's HiGHS interface."""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from typing import Any

from stevfns.expressions import Call, Constant, Expr
from stevfns.model import Model, Ref
from stevfns.solution import (
    OptimizationError,
    Solution,
    UnsupportedModelError,
    check_fixed_rows,
)


def _accumulate(rule: Expr, scale: float, coefficients: MutableMapping[int, float]) -> float:
    """Add scaled linear coefficients in place and return the constant part."""
    if isinstance(rule, Constant):
        return scale * rule.value
    if isinstance(rule, Ref):
        coefficients[rule.index] = coefficients.get(rule.index, 0.0) + scale
        return 0.0
    if isinstance(rule, Call):
        if rule.op == "add":
            left, right = rule.args
            return math.fsum(
                (
                    _accumulate(left, scale, coefficients),
                    _accumulate(right, scale, coefficients),
                )
            )
        if rule.op == "mul":
            left, right = rule.args
            if isinstance(left, Constant):
                return _accumulate(right, scale * left.value, coefficients)
            if isinstance(right, Constant):
                return _accumulate(left, scale * right.value, coefficients)
    raise UnsupportedModelError("SciPyBackend requires affine rules. Try CVXPYBackend.")


class SciPyBackend:
    """Send sparse affine models directly to HiGHS via scipy.optimize.linprog.

    Keyword options are forwarded in linprog's options dictionary.
    """

    def __init__(self, **options: Any) -> None:
        self.options = options

    def solve(self, model: Model) -> Solution:
        """Assemble and solve an LP or MILP in the original column order."""
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix

        check_fixed_rows(model)
        if not model.variables:
            return Solution((), "constant")

        objective: dict[int, float] = {}
        for key, rule in model.costs.items():
            _accumulate(rule, model.probabilities[key[0]], objective)

        n = len(model.variables)
        data: list[float] = []
        indices: list[int] = []
        indptr = [0]
        equalities: list[int] = []
        inequalities: list[int] = []
        rhs = np.empty(len(model.rows))
        for i, row in enumerate(model.rows):
            coefficients: dict[int, float] = {}
            rhs[i] = -math.fsum(_accumulate(term, 1.0, coefficients) for term in row.terms)
            indices.extend(coefficients)
            data.extend(coefficients.values())
            indptr.append(len(data))
            (equalities if row.kind == "conserve" else inequalities).append(i)

        matrix = csr_matrix((data, indices, indptr), shape=(len(model.rows), n))
        states = [var.state for var in model.variables]
        # Build dense bounds by column. A tuple per variable can trigger
        # expensive collection of the whole expanded graph during assembly.
        bounds = np.column_stack(
            ([state.lower for state in states], [state.upper for state in states])
        )
        integer = None
        if any(state.kind != "continuous" for state in states):
            integer = [int(state.kind != "continuous") for state in states]
        # Preserve the input row order without copying a homogeneous matrix.
        if not inequalities:
            a_eq, b_eq, a_ub, b_ub = matrix, rhs, None, None
        elif not equalities:
            a_eq, b_eq, a_ub, b_ub = None, None, matrix, rhs
        else:
            a_eq, b_eq = matrix[equalities], rhs[equalities]
            a_ub, b_ub = matrix[inequalities], rhs[inequalities]
        result = linprog(
            c=[objective.get(i, 0.0) for i in range(n)],
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            integrality=integer,
            method="highs",
            options=self.options,
        )
        if not result.success:
            statuses = {1: "limit", 2: "infeasible", 3: "unbounded"}
            raise OptimizationError(statuses.get(result.status, "solver_error"), result.message)

        duals = None
        if integer is None:
            # HiGHS reports derivatives with respect to the right-hand side.
            prices = np.empty(len(model.rows))
            prices[equalities] = -result.eqlin.marginals
            prices[inequalities] = -result.ineqlin.marginals
            duals = tuple(map(float, prices))
        return Solution(tuple(map(float, result.x)), "scipy-highs", duals)

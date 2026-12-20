"""Direct sparse LP and MILP translation for SciPy's HiGHS interface."""

from __future__ import annotations

from typing import Any

from stevfns.model import Model
from stevfns.solution import OptimizationError, Solution, check_fixed_rows

from ._linear import assemble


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

        if not model.variables:
            check_fixed_rows(model)
            return Solution((), "constant")

        lp = assemble(model)
        matrix, rhs = lp.matrix, lp.rhs
        equalities, inequalities = lp.equalities, lp.inequalities
        # Preserve the input row order without copying a homogeneous matrix.
        if not inequalities:
            a_eq, b_eq, a_ub, b_ub = matrix, rhs, None, None
        elif not equalities:
            a_eq, b_eq, a_ub, b_ub = None, None, matrix, rhs
        else:
            a_eq, b_eq = matrix[equalities], rhs[equalities]
            a_ub, b_ub = matrix[inequalities], rhs[inequalities]
        result = linprog(
            c=lp.cost,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=lp.bounds,
            integrality=lp.integer,
            method="highs",
            options=self.options,
        )
        if not result.success:
            statuses = {1: "limit", 2: "infeasible", 3: "unbounded"}
            raise OptimizationError(statuses.get(result.status, "solver_error"), result.message)

        duals = None
        if lp.integer is None:
            # HiGHS reports derivatives with respect to the right-hand side.
            prices = np.empty(len(model.rows))
            prices[equalities] = -result.eqlin.marginals
            prices[inequalities] = -result.ineqlin.marginals
            duals = tuple(map(float, prices))
        return Solution(tuple(map(float, result.x)), "scipy-highs", duals)

"""Disciplined convex programming with CVXPY."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, assert_never

from stevfns.expressions import Call, Constant, Expr
from stevfns.model import Model, Ref
from stevfns.solution import (
    OptimizationError,
    Solution,
    UnsupportedModelError,
    check_fixed_rows,
)

if TYPE_CHECKING:
    import cvxpy as cp


def _translate(rule: Expr, variables: list[cp.Variable]) -> cp.Expression:
    import cvxpy as cp

    if isinstance(rule, Ref):
        return variables[rule.index]
    if isinstance(rule, Constant):
        return cp.Constant(rule.value)
    if not isinstance(rule, Call):
        raise TypeError("Expected a compiled expression")
    args = [_translate(arg, variables) for arg in rule.args]
    match rule.op:
        case "add":
            return args[0] + args[1]
        case "mul":
            return args[0] * args[1]
        case "square":
            return cp.square(args[0])
        case "abs":
            return cp.abs(args[0])
        case "sqrt":
            return cp.sqrt(args[0])
        case "max":
            return cp.maximum(*args)
        case _:
            assert_never(rule.op)


class CVXPYBackend:
    """Translate scalar rules to CVXPY, checking DCP before solving.

    Uses Clarabel for continuous problems and SciPy/HiGHS for mixed-integer
    linear problems by default. Pass a solver name and its keyword options to
    select another installed CVXPY solver.
    """

    def __init__(self, solver: str | None = None, **options: Any) -> None:
        self.solver = solver
        self.options = options

    def solve(self, model: Model) -> Solution:
        """Solve a compiled model and return values in column and row order."""
        import cvxpy as cp

        check_fixed_rows(model)
        if not model.variables:
            return Solution((), "constant")

        variables = []
        bounds = []
        for i, var in enumerate(model.variables):
            state = var.state
            x = cp.Variable(name=f"x{i}", integer=state.kind != "continuous")
            variables.append(x)
            if math.isfinite(state.lower):
                bounds.append(x >= state.lower)
            if math.isfinite(state.upper):
                bounds.append(x <= state.upper)

        costs = []
        for key, rule in model.costs.items():
            cost = _translate(rule, variables)
            if not cost.is_convex():
                raise UnsupportedModelError(f"Cost at {key} must be DCP convex")
            costs.append(model.probabilities[key[0]] * cost)
        constraints = []
        for row in model.rows:
            residual = sum((_translate(term, variables) for term in row.terms), cp.Constant(0))
            constraint = residual == 0 if row.kind == "conserve" else residual <= 0
            if not constraint.is_dcp():
                requirement = "affine" if row.kind == "conserve" else "convex"
                raise UnsupportedModelError(
                    f"{row.kind} residual at {row.key} must be DCP {requirement}"
                )
            constraints.append(constraint)

        problem = cp.Problem(cp.Minimize(sum(costs)), bounds + constraints)
        mixed = problem.is_mixed_integer()
        solver = self.solver or ("SCIPY" if mixed else "CLARABEL")
        try:
            problem.solve(solver=solver, **self.options)
        except cp.error.SolverError as exc:
            raise OptimizationError("solver_error", f"{solver}: {exc}") from exc
        if problem.status != cp.OPTIMAL:
            raise OptimizationError(str(problem.status), solver)
        if any(x.value is None for x in variables):
            raise OptimizationError("invalid_solution", "Solver omitted a variable")
        duals = None
        if not mixed and all(c.dual_value is not None for c in constraints):
            duals = tuple(float(c.dual_value) for c in constraints)
        return Solution(tuple(float(x.value) for x in variables), solver, duals)

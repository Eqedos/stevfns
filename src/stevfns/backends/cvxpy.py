"""Disciplined convex programming with CVXPY."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any, assert_never, cast

import numpy as np

from stevfns.expressions import Call, Constant, Expr
from stevfns.model import Key, Model, Ref
from stevfns.solution import (
    OptimizationError,
    Solution,
    UnsupportedModelError,
    check_fixed_rows,
)

if TYPE_CHECKING:
    import cvxpy as cp


def _shape(rule: Expr) -> Hashable:
    """Group matching expression trees without hiding coefficient signs from DCP."""
    if isinstance(rule, Ref):
        return "column"
    if isinstance(rule, Constant):
        return "constant", (rule.value > 0) - (rule.value < 0)
    if isinstance(rule, Call):
        return rule.op, tuple(map(_shape, rule.args))
    raise TypeError("Expected a compiled expression")


def _translate(rules: Sequence[Expr], x: cp.Variable) -> cp.Expression:
    """Translate an equal-shape group across times and scenarios in one pass."""
    import cvxpy as cp

    rule = rules[0]
    if isinstance(rule, Ref):
        return x[[r.index for r in cast(Sequence[Ref], rules)]]
    if isinstance(rule, Constant):
        return cp.Constant([r.value for r in cast(Sequence[Constant], rules)])
    if not isinstance(rule, Call):
        raise TypeError("Expected a compiled expression")
    operands = zip(*(r.args for r in cast(Sequence[Call], rules)), strict=True)
    args = [_translate(group, x) for group in operands]
    match rule.op:
        case "add":
            return args[0] + args[1]
        case "mul":
            return cp.multiply(args[0], args[1])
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

        states = [var.state for var in model.variables]
        discrete = [i for i, state in enumerate(states) if state.kind != "continuous"]
        x = cp.Variable(len(states), integer=(discrete,) if discrete else False)
        lower = np.array([state.lower for state in states], dtype=float)
        upper = np.array([state.upper for state in states], dtype=float)
        bounds = []
        if (mask := np.isfinite(lower)).any():
            bounds.append(x[mask] >= lower[mask])
        if (mask := np.isfinite(upper)).any():
            bounds.append(x[mask] <= upper[mask])

        cost_groups: dict[Hashable, list[Key]] = defaultdict(list)
        for key, rule in model.costs.items():
            cost_groups[_shape(rule)].append(key)
        costs = []
        for keys in cost_groups.values():
            cost = _translate([model.costs[key] for key in keys], x)
            if not cost.is_convex():
                raise UnsupportedModelError(f"Cost at {keys[0]} must be DCP convex")
            weights = np.array([model.probabilities[key[0]] for key in keys])
            costs.append(weights @ cost)

        row_groups: dict[Hashable, list[int]] = defaultdict(list)
        for i, row in enumerate(model.rows):
            row_groups[row.kind, tuple(map(_shape, row.terms))].append(i)
        constraints = []
        for indices in row_groups.values():
            row = model.rows[indices[0]]
            operands = zip(*(model.rows[i].terms for i in indices), strict=True)
            residual = sum(_translate(group, x) for group in operands)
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
        if x.value is None:
            raise OptimizationError("invalid_solution", "Solver omitted a variable")
        duals = None
        if not mixed and all(c.dual_value is not None for c in constraints):
            prices = np.empty(len(model.rows))
            for indices, constraint in zip(row_groups.values(), constraints, strict=True):
                prices[indices] = constraint.dual_value
            duals = tuple(map(float, prices))
        return Solution(tuple(map(float, x.value)), solver, duals)

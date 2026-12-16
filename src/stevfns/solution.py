"""Contract for optimization backends and verification of primal solutions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .expressions import _number
from .model import Model, Ref, Row, evaluate


class OptimizationError(RuntimeError):
    """The solver could not return a usable optimum."""

    def __init__(self, status: str, message: str = "") -> None:
        self.status = status
        super().__init__(f"{status}: {message}" if message else status)


class UnsupportedModelError(ValueError):
    """The requested backend cannot represent this model."""


class Backend(Protocol):
    """Supply optimal values in model column order or raise OptimizationError."""

    def solve(self, model: Model) -> Solution: ...


@dataclass(frozen=True)
class Solution:
    """Primal values and optional multipliers in the model's row order."""

    values: tuple[float, ...]
    solver: str
    duals: tuple[float, ...] | None = None


def check_fixed_rows(model: Model) -> None:
    """Catch impossible boundary demands even if the objective is unbounded."""
    for row in model.rows:
        if any(isinstance(leaf, Ref) for term in row.terms for leaf in term.leaves()):
            continue
        check_fixed_row(row)


def check_fixed_row(row: Row) -> None:
    """Check a row known to contain no variable references."""
    value = row.residual(())
    error = abs(value) if row.kind == "conserve" else value
    if error > 1e-9:
        raise OptimizationError("infeasible", f"Fixed {row.kind} row at {row.key}")


def verify(model: Model, solution: Solution, tolerance: float) -> float:
    """Check feasibility and return the largest absolute violation."""
    if _number(tolerance) < 0:
        raise ValueError("tolerance cannot be negative")
    values = solution.values
    if len(values) != len(model.variables) or not all(map(math.isfinite, values)):
        raise OptimizationError("invalid_solution", "Expected one finite value per variable")
    if solution.duals is not None and (
        len(solution.duals) != len(model.rows) or not all(map(math.isfinite, solution.duals))
    ):
        raise OptimizationError("invalid_solution", "Expected one finite dual per row")

    worst = 0.0
    where = ""
    for var, value in zip(model.variables, values, strict=True):
        state = var.state
        error = max(state.lower - value, value - state.upper, 0.0)
        if state.kind != "continuous":
            error = max(error, abs(value - round(value)))
        if error > worst:
            worst, where = error, str(var)
    try:
        for row in model.rows:
            residual = row.residual(values)
            if not math.isfinite(residual):
                raise ValueError(f"Nonfinite residual at {row.key}")
            error = abs(residual) if row.kind == "conserve" else max(0.0, residual)
            if error > worst:
                worst, where = error, f"{row.kind} {row.key}"
        for flow in model.flows:
            _number(evaluate(flow.rule, values))
        _number(model.objective(values))
    except (ValueError, ArithmeticError) as exc:
        raise OptimizationError("invalid_solution", str(exc)) from exc
    if worst > tolerance:
        raise OptimizationError("invalid_solution", f"Violation {worst:.4g} at {where}")
    return worst

"""Exact LP epigraphs for convex, piecewise affine STEVFNs expressions."""

from __future__ import annotations

import math
from dataclasses import replace
from types import MappingProxyType

from stevfns.expressions import Call, Constant, Expr, State
from stevfns.model import Key, Model, Ref, Row, Variable
from stevfns.solution import OptimizationError, Solution, UnsupportedModelError, verify


def linearize(model: Model, previous: Model | None = None) -> Model:
    """Append private columns and rows, preserving all original indices.

    A new variable t >= f(x) can replace f only where decreasing t
    preserves feasibility and cannot increase cost. Track the sign in the
    *compiled residual*, which already accounts for the direction of flows.
    An equality or the argument of abs requires an affine expression.
    """
    extras: list[Variable] = []
    columns = dict(model.columns)
    limits: list[Row] = []

    def convert(rule: Expr, key: Key, sign: int) -> Expr:
        if not isinstance(rule, Call):
            return rule
        left = rule.args[0]
        if rule.op == "add":
            return convert(left, key, sign) + convert(rule.args[1], key, sign)
        if rule.op == "mul":
            factor, term = rule.args
            if isinstance(term, Constant):
                factor, term = term, factor
            if isinstance(factor, Constant):
                return factor * convert(term, key, -sign if factor.value < 0 else sign)
        if rule.op not in ("abs", "max") or sign <= 0:
            raise UnsupportedModelError(
                f"Cannot represent {rule.op} at {key} with a convex LP epigraph. "
                "Use affine equalities and convex piecewise linear costs and limits."
            )
        branches: tuple[Expr, ...]
        if rule.op == "abs":
            value = convert(left, key, 0)
            branches = (value, -value)
        else:
            branches = tuple(convert(arg, key, 1) for arg in rule.args)
        index = len(model.variables) + len(extras)
        name = f"_epigraph_{index}"
        while (*key, name) in columns:
            name += "_"
        state = State(name, lower=-math.inf)
        extras.append(Variable(*key, state))
        columns[(*key, name)] = index
        bound = Ref(index)
        limits.extend(Row(key, "limit", (branch, -bound)) for branch in branches)
        return bound

    costs = {key: convert(rule, key, 1) for key, rule in model.costs.items()}
    rows = []
    for row in model.rows:
        sign = 0 if row.kind == "conserve" else 1
        terms = tuple(convert(term, row.key, sign) for term in row.terms)
        rows.append(Row(row.key, row.kind, terms))
    variables = model.variables + tuple(extras)
    # The caller supplies a previous lift only for the same source layout.
    # The native update still checks the exact matrix and row kinds.
    if previous is not None and variables == previous.variables:
        variables = previous.variables
    return replace(
        model,
        costs=MappingProxyType(costs),
        columns=MappingProxyType(columns),
        variables=variables,
        rows=tuple(rows + limits),
    )


def project(original: Model, lifted: Model, solution: Solution) -> Solution:
    """Return just the public decisions and row prices after checking both models."""
    verify(lifted, solution, 1e-6)
    values = solution.values[: len(original.variables)]
    duals = solution.duals[: len(original.rows)] if solution.duals is not None else None
    projected = Solution(values, solution.solver, duals)
    verify(original, projected, 1e-6)
    difference = abs(lifted.objective(solution.values) - original.objective(values))
    if difference > 1e-6:
        raise OptimizationError("invalid_solution", f"LP epigraph cost differs by {difference}")
    return projected

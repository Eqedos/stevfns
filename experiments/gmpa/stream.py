"""Build an affine GMPA problem one asset at a time, preserving global balances."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from adapter import Asset, Case, Expressions, _sum
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import stevfns as st
from stevfns.backends._linear import LinearProgram, _accumulate
from stevfns.expressions import _label, expression


@dataclass
class TableIndex:
    """Only an export needs to retain labels for the global rows and columns."""

    columns: dict[str, slice] = field(default_factory=dict)
    balances: dict[tuple[str, st.Time], int] = field(default_factory=dict)


@dataclass
class Assembly:
    lp: LinearProgram
    constant: float
    decisions: list[tuple[cp.Variable, NDArray[np.intp]]]

    def solve(
        self, backend: st.ScreenedHighsBackend
    ) -> tuple[NDArray[np.float64], st.Solution, float, float]:
        """Check all rows and variables in the assembled continuous problem."""
        lp = self.lp
        solution = backend._solve_once(lp) if len(lp.cost) else st.Solution((), "constant")
        x = np.asarray(solution.values, dtype=float)
        if x.shape != lp.cost.shape or not np.isfinite(x).all():
            raise st.OptimizationError("invalid_solution", "Expected one value per column")
        if solution.duals is not None and (
            len(solution.duals) != len(lp.rhs) or not np.isfinite(solution.duals).all()
        ):
            raise st.OptimizationError("invalid_solution", "Expected one price per row")
        residual = lp.matrix @ x - lp.rhs
        objective = float(lp.cost @ x) + self.constant
        if not np.isfinite(residual).all() or not math.isfinite(objective):
            raise st.OptimizationError("invalid_solution", "Nonfinite result")
        error = max(
            float(np.max(lp.bounds[:, 0] - x, initial=0)),
            float(np.max(x - lp.bounds[:, 1], initial=0)),
            float(np.max(residual, initial=0)),
            float(np.max(-residual[lp.equalities], initial=0)),
        )
        if error > 1e-6:
            raise st.OptimizationError("invalid_solution", f"Violation {error:.4g}")
        return x, solution, objective, error

    def audit(
        self, case: Case, x: NDArray[np.float64], objective: float
    ) -> tuple[float, float]:
        return case.replay(((v, x[cols]) for v, cols in self.decisions), objective)


class _Rows:
    """Append one block's coefficients in their original insertion order."""

    def __init__(self) -> None:
        self.data = array("d")
        self.indices = array("i")
        self.indptr = array("i", [0])

    def append(self, values: dict[int, float], columns: list[int]) -> None:
        self.data.extend(values.values())
        self.indices.extend(columns[col] for col in values)
        self.indptr.append(len(self.data))

    def matrix(self, n: int) -> csr_matrix:
        return csr_matrix(
            (np.asarray(self.data), np.asarray(self.indices), np.asarray(self.indptr)),
            shape=(len(self.indptr) - 1, n),
        )


class _AssetRows:
    """Index a single occurrence while visiting its cost, limits and ports."""

    def __init__(self, case: Case, asset: Asset) -> None:
        self.index: dict[str, int] = {}
        self.states: list[st.State] = []
        self.decisions = {}
        rules = Expressions(asset.name, self.decisions)
        cost = rules.cost(asset.cost)
        endpoints = case._endpoints(asset, rules, fresh=True)
        self.cost: dict[int, float] = {}
        self.constant = _accumulate(expression(cost), 1.0, self.cost, self.column)
        self.limits = []
        for values, bound in rules.envelopes:
            # Each peak introduces one private bound. Visit its column
            # after the first component, as in the rule value - bound.
            for value in values:
                coeff: dict[int, float] = {}
                rhs = -_accumulate(expression(value), 1.0, coeff, self.column)
                coeff[self.column(bound)] = -1.0
                self.limits.append((coeff, rhs))

        self.flows: dict[tuple[str, int], tuple[dict[int, float], list[float]]] = {}
        # A process visits inputs first. Merge opposite directions at one
        # endpoint in that order, retaining a zero after cancellation.
        for output in (False, True):
            for (name, time, supply), values in endpoints.items():
                if supply != output:
                    continue
                if isinstance(time, bool) or not isinstance(time, int):
                    raise TypeError("Expected integer endpoint times")
                coeff, amounts = self.flows.setdefault((name, time), ({}, []))
                scale = -1.0 if output else 1.0
                value = _accumulate(expression(_sum(values)), scale, coeff, self.column)
                if value:
                    amounts.append(value)

        # Unused vector elements have a zero coefficient in the scalar
        # cost. Place them after cost states and before limits and ports.
        n = len(self.states)
        for decision in self.decisions.values():
            for state in decision.states:
                if state.name not in self.index:
                    self.column(state)
        self.order = list(range(n))
        start = len(self.cost)
        self.order[start:start] = range(n, len(self.states))

    def column(self, state: st.State) -> int:
        j = self.index.setdefault(state.name, len(self.index))
        if j == len(self.states):
            self.states.append(state)
        elif self.states[j] is not state and self.states[j] != state:
            raise ValueError(f"Conflicting definitions of state {state.name!r}")
        return j


def assemble_case(case: Case, *, tables: TableIndex | None = None) -> Assembly:
    """Combine local limits and resource terms in the order of Case.network()."""
    costs = array("d")
    constants: list[float] = []
    bounds = array("d")
    decisions = []
    seen = set()
    limits, flows = _Rows(), _Rows()
    rhs = array("d")
    if tables is not None and (tables.columns or tables.balances):
        raise ValueError("Use a new table index for each fresh solve")
    nodes: dict[tuple[str, st.Time], int] = {} if tables is None else tables.balances
    destination = array("i")
    amounts: list[list[float]] = []
    names = set()
    for resource, _ in case.balances:
        _label(resource)
    for asset in case.assets:
        _label(asset.name)
        if asset.name in names:
            raise ValueError(f"Duplicate asset name {asset.name}")
        names.add(asset.name)
        block = _AssetRows(case, asset)
        constants.append(block.constant)
        columns = [0] * len(block.order)
        if tables is not None:
            tables.columns[asset.name] = slice(len(costs), len(costs) + len(columns))
        for j in block.order:
            state = block.states[j]
            if state.kind != "continuous":
                raise st.UnsupportedModelError("Expected continuous decisions")
            columns[j] = len(costs)
            bounds.extend((state.lower, state.upper))
            costs.append(block.cost.get(j, 0.0))
        for d in block.decisions.values():
            if d.source.id in seen:
                raise st.UnsupportedModelError("Cross-asset variables require explicit links")
            seen.add(d.source.id)
            indices = [columns[block.index[s.name]] for s in d.states]
            decisions.append((d.source, np.asarray(indices, dtype=np.intp)))
        for coeff, bound in block.limits:
            limits.append(coeff, columns)
            rhs.append(bound)
        for key, (coeff, terms) in block.flows.items():
            node = nodes.setdefault(key, len(nodes))
            if node == len(amounts):
                amounts.append([])
            amounts[node].extend(terms)
            if coeff:
                flows.append(coeff, columns)
                destination.append(node)
        del block

    if nodes.keys() != case.balances.keys():
        raise ValueError("Original balance endpoints changed")
    # Local limits precede balances. Regroup flows using a stable permutation
    # so the coefficient order matches the ordinary scalar compiler.
    n = len(costs)
    start = len(rhs)
    equalities = []
    inequalities = list(range(start))
    for key, index in nodes.items():
        (inequalities if case.balances[key] else equalities).append(start + index)
        rhs.append(-math.fsum(amounts[index]))
    del nodes, amounts
    a, f = limits.matrix(n), flows.matrix(n)
    targets = np.repeat(np.asarray(destination), np.diff(f.indptr))
    order = targets.argsort(kind="stable")
    ends = np.bincount(targets, minlength=len(rhs) - start).cumsum(dtype=np.int32)
    matrix = csr_matrix(
        (
            np.concatenate((a.data, f.data[order])),
            np.concatenate((a.indices, f.indices[order])),
            np.concatenate((a.indptr, ends + a.nnz)),
        ),
        shape=(len(rhs), n),
    )
    lp = LinearProgram(
        np.asarray(costs),
        matrix,
        np.asarray(rhs),
        equalities,
        inequalities,
        np.asarray(bounds).reshape(-1, 2),
        None,
    )
    # A constant contribution from one asset may be balanced by another.
    # Reject impossible fixed rows only after merging the whole network.
    fixed = np.diff(matrix.indptr) == 0
    if fixed.any():
        error = -lp.rhs
        error[equalities] = abs(error[equalities])
        if np.any(error[fixed] > 1e-9):
            raise st.OptimizationError("infeasible", "Fixed row in assembled LP")
    return Assembly(lp, math.fsum(constants), decisions)

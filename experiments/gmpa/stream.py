"""Build an affine GMPA problem one asset at a time, preserving global balances."""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from adapter import Case
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

import stevfns as st
from stevfns.backends._linear import LinearProgram, _accumulate


@dataclass
class Assembly:
    lp: LinearProgram
    constant: float
    decisions: list[tuple[cp.Variable, NDArray[np.intp]]]

    def solve(
        self, backend: st.ScreenedHighsBackend
    ) -> tuple[NDArray[np.float64], str, float, float]:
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
        return x, solution.solver, objective, error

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

    def append(self, values: dict[int, float], offset: int) -> None:
        self.data.extend(values.values())
        self.indices.extend(offset + col for col in values)
        self.indptr.append(len(self.data))

    def matrix(self, n: int) -> csr_matrix:
        return csr_matrix(
            (np.asarray(self.data), np.asarray(self.indices), np.asarray(self.indptr)),
            shape=(len(self.indptr) - 1, n),
        )


def assemble_case(case: Case) -> Assembly:
    """Combine local limits and resource terms in the order of Case.network()."""
    costs = array("d")
    constants: list[float] = []
    bounds = array("d")
    decisions = []
    seen = set()
    limits, flows = _Rows(), _Rows()
    rhs = array("d")
    nodes: dict[tuple[str, st.Time], int] = {}
    destination = array("i")
    amounts: list[list[float]] = []
    names = set()
    for asset in case.assets:
        if asset.name in names:
            raise ValueError(f"Duplicate asset name {asset.name}")
        names.add(asset.name)
        subset = {
            (e.resource, e.time): case.balances[e.resource, e.time] for e in asset.endpoints
        }
        network, local = Case([asset], subset, case.select).network()
        model = network.compile()
        offset = len(costs)
        for d in local:
            if d.source.id in seen:
                raise st.UnsupportedModelError("Cross-asset variables require explicit links")
            seen.add(d.source.id)
            columns = [offset + model.columns["base", d.process, 0, s.name] for s in d.states]
            decisions.append((d.source, np.asarray(columns, dtype=np.intp)))
        cost: dict[int, float] = {}
        for rule in model.costs.values():
            constants.append(_accumulate(rule, 1.0, cost))
        for j, var in enumerate(model.variables):
            if var.state.kind != "continuous":
                raise st.UnsupportedModelError("Expected continuous decisions")
            bounds.extend((var.state.lower, var.state.upper))
            costs.append(cost.get(j, 0.0))
        for row in model.rows:
            coeff: dict[int, float] = {}
            terms = [_accumulate(rule, 1.0, coeff) for rule in row.terms]
            if row.kind == "limit":
                limits.append(coeff, offset)
                rhs.append(-math.fsum(terms))
                continue
            _, name, t = row.key
            node = nodes.setdefault((name, t), len(nodes))
            if node == len(amounts):
                amounts.append([])
            amounts[node].extend(x for x in terms if x)
            if coeff:
                flows.append(coeff, offset)
                destination.append(node)
        del network, local, model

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

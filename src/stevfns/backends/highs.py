"""An optional, reusable direct HiGHS adapter for continuous linear programs."""

from __future__ import annotations

import math
from importlib import import_module
from threading import Lock
from typing import Any

import numpy as np

from stevfns.model import Model
from stevfns.solution import (
    OptimizationError,
    Solution,
    UnsupportedModelError,
    check_fixed_rows,
)

from ._linear import LinearProgram, assemble, objective_vector, row_data


class _LinearSession:
    """One native instance and the exact LP loaded in it."""

    def __init__(self, lp: LinearProgram, options: dict[str, Any]) -> None:
        try:
            hs = import_module("highspy")
        except ImportError as exc:
            raise ImportError("Install stevfns[highs] for HighsBackend") from exc

        self._hs = hs
        self.lp = lp
        if lp.integer is not None:
            raise UnsupportedModelError(
                "HighsBackend supports continuous LPs. Try SciPyBackend."
            )
        self.h = h = hs.Highs()
        for name, value in {"output_flag": False, **options}.items():
            if h.setOptionValue(name, value) != hs.HighsStatus.kOk:
                raise ValueError(f"Invalid HiGHS option {name}={value!r}")
        self._check(
            h.addCols(len(lp.cost), lp.cost, lp.bounds[:, 0], lp.bounds[:, 1], 0, [], [], [])
        )
        if len(lp.rhs):
            lower = np.full(len(lp.rhs), -math.inf)
            lower[lp.equalities] = lp.rhs[lp.equalities]
            a = lp.matrix
            if np.any(a.data == 0):
                a = a.copy()
                a.eliminate_zeros()
            self._check(
                h.addRows(len(lp.rhs), lower, lp.rhs, a.nnz, a.indptr, a.indices, a.data)
            )

    def _check(self, status: Any) -> None:
        # Even a warning on input can mean HiGHS changed the matrix.
        if status != self._hs.HighsStatus.kOk:
            raise OptimizationError("solver_error", f"HiGHS rejected LP data ({status})")

    def solve(self) -> Solution:
        h, hs = self.h, self._hs
        status = h.run()
        result = h.getModelStatus()
        if result != hs.HighsModelStatus.kOptimal or status == hs.HighsStatus.kError:
            reason = {
                hs.HighsModelStatus.kInfeasible: "infeasible",
                hs.HighsModelStatus.kUnbounded: "unbounded",
                hs.HighsModelStatus.kUnboundedOrInfeasible: "unbounded_or_infeasible",
                hs.HighsModelStatus.kTimeLimit: "limit",
                hs.HighsModelStatus.kIterationLimit: "limit",
            }.get(result, "solver_error")
            raise OptimizationError(reason, h.modelStatusToString(result))
        solution = h.getSolution()
        if not solution.value_valid or not solution.dual_valid:
            raise OptimizationError("invalid_solution", "HiGHS returned incomplete LP results")
        return Solution(
            tuple(solution.col_value), "highs", tuple(-v for v in solution.row_dual)
        )


class _Session(_LinearSession):
    """Keep the compiled layout only for a reusable model."""

    def __init__(self, model: Model, options: dict[str, Any]) -> None:
        self.model = model
        super().__init__(assemble(model), options)

    def update(self, model: Model) -> bool:
        """Retain the basis only across matching columns and row coefficients."""
        old = self.model
        if old.variables is not model.variables or len(model.rows) != len(old.rows):
            return False

        matrix = self.lp.matrix
        changed = []
        bounds = []
        for i, row in enumerate(model.rows):
            if row is old.rows[i]:
                continue
            if row.kind != old.rows[i].kind:
                return False
            coefficients, rhs = row_data(row)
            start, end = matrix.indptr[i], matrix.indptr[i + 1]
            if end - start != len(coefficients) or any(
                coefficients.get(matrix.indices[j]) != matrix.data[j] for j in range(start, end)
            ):
                return False
            if rhs != self.lp.rhs[i]:
                changed.append(i)
                bounds.append(rhs)

        if model.costs is not old.costs or model.probabilities is not old.probabilities:
            cost = objective_vector(model)
            cols = np.flatnonzero(cost != self.lp.cost).astype(np.int32)
            if cols.size:
                self._check(self.h.changeColsCost(len(cols), cols, cost[cols]))
                self.lp.cost = cost

        if changed:
            rows = np.asarray(changed, dtype=np.int32)
            lower = [
                b if model.rows[i].kind == "conserve" else -math.inf
                for i, b in zip(changed, bounds, strict=True)
            ]
            bulk = getattr(self.h, "changeRowsBounds", None)
            if bulk is None:  # highspy 1.12
                for index, lo, hi in zip(changed, lower, bounds, strict=True):
                    self._check(self.h.changeRowBounds(index, lo, hi))
            else:
                self._check(bulk(len(rows), rows, lower, bounds))
            self.lp.rhs[rows] = bounds
        self.model = model
        return True


class HighsBackend:
    """Solve continuous LPs with highspy and retain a basis for parameter updates.

    Reuse an instance across calls to Network.optimize on the same network.
    Changes to cost or row bounds can reuse the LP. Changes to the matrix
    or network layout rebuild it. Keyword arguments set native solver options.
    """

    def __init__(self, **options: Any) -> None:
        self._options = options
        self._session: _Session | None = None
        self._lock = Lock()

    def solve(self, model: Model) -> Solution:
        """Solve in original row order, discarding partial updates on errors."""
        if not model.variables:
            check_fixed_rows(model)
            return Solution((), "constant")
        with self._lock:
            session, self._session = self._session, None
            result, self._session = self._run(model, session)
            return result

    def _run(self, model: Model, session: _Session | None) -> tuple[Solution, _Session]:
        reused = session is not None and session.update(model)
        if not reused or session is None:
            session = _Session(model, self._options)
        return self._solve_session(session, reused), session

    def _solve_session(self, session: _Session, reused: bool) -> Solution:
        return session.solve()

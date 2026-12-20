"""Opt-in active-set screening and full LP optimality checks for large sparse LPs."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from stevfns.solution import Solution

from ._interior import Estimate, estimate
from ._linear import LinearProgram
from ._newton import Mask, Vector
from .highs import HighsBackend, _Session

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Certificate:
    """Absolute errors computed with the original unscaled LP."""

    primal: float
    dual: float
    gap: float
    complementarity: float

    @property
    def valid(self) -> bool:
        return all(
            0 <= error <= 1e-7
            for error in (self.primal, self.dual, self.gap, self.complementarity)
        )


@dataclass(frozen=True)
class ScreeningStats:
    """Work done by the most recent successful nonconstant solve."""

    method: str
    iterations: int
    system_size: int
    primal_columns: int
    native_solves: int
    estimate_s: float
    highs_s: float
    certificate: Certificate | None


def _certificate(lp: LinearProgram, x: Vector, w: Vector) -> Certificate:
    """Check every column and row, including omitted variables and zero prices.

    For the library's residual convention, s = b - Ax and r = c + Aᵀw.
    Weak duality gives the lower bound -bᵀw for any feasible price vector.
    The absolute products catch cancellations in the signed objective gap.
    """
    s = lp.rhs - lp.matrix @ x
    r = lp.cost + lp.matrix.T @ w
    free = np.isneginf(lp.bounds[:, 0])
    if not all(np.isfinite(v).all() for v in (x, w, s, r)):
        return Certificate(np.inf, np.inf, np.inf, np.inf)

    def worst(values: Vector) -> float:
        return float(np.max(values, initial=0.0))

    return Certificate(
        primal=max(worst(-x[~free]), worst(-s), worst(abs(s[lp.equalities]))),
        dual=max(worst(-w[lp.inequalities]), worst(-r), worst(abs(r[free]))),
        gap=abs(float(lp.cost @ x + lp.rhs @ w)),
        complementarity=float(abs(x * r).sum() + abs(s * w).sum()),
    )


class _Trials:
    """Disposable restrictions. An unsuccessful trial says nothing about the full LP."""

    def __init__(self, session: _Session, options: dict[str, Any]) -> None:
        self.original = session.h
        self.hs = session._hs
        self.options = options
        self.lp = session.lp
        self.a = self.lp.matrix
        if np.any(self.a.data == 0):
            self.a = self.a.copy()
            self.a.eliminate_zeros()
        self.equality = np.zeros(len(self.lp.rhs), dtype=bool)
        self.equality[self.lp.equalities] = True
        self.free = np.isneginf(self.lp.bounds[:, 0])
        self.elapsed = 0.0
        self.solves = 0
        self.columns = 0
        self.remaining = max(2000, len(self.lp.cost))
        self.basis: Any = None

    def _minimize(
        self, a: csr_matrix, c: Vector, lower: Vector, b: Vector, equality: Mask
    ) -> Vector | None:
        """Solve min cᵀx, Ax ≤ b with the indicated equalities and lower bounds."""
        if self.remaining <= 0 or not len(c):
            return None
        hs = self.hs
        h = hs.Highs()
        ok = hs.HighsStatus.kOk
        options = {**self.options, "presolve": "on", "simplex_iteration_limit": self.remaining}
        for key, value in options.items():
            if h.setOptionValue(key, value) != ok:
                return None
        upper = np.full(len(c), np.inf)
        if h.addCols(len(c), c, lower, upper, 0, [], [], []) != ok:
            return None
        lo = np.where(equality, b, -np.inf)
        if h.addRows(len(b), lo, b, a.nnz, a.indptr, a.indices, a.data) != ok:
            return None
        self.solves += 1
        status = h.run()
        self.elapsed += h.getRunTime()
        self.remaining -= max(0, h.getInfo().simplex_iteration_count)
        if (
            status == hs.HighsStatus.kError
            or h.getModelStatus() != hs.HighsModelStatus.kOptimal
        ):
            return None
        result = h.getSolution()
        self.basis = h.getBasis()
        return np.asarray(result.col_value) if result.value_valid else None

    def _seed_update(self, active: Mask) -> None:
        """Translate the final dual basis into a starting basis of the full LP.

        A nonbasic dual row corresponds to a basic primal column. A basic
        dual variable fixes the original row at its upper bound. Restore the
        omitted rows with basic slacks. The next solve must optimize again
        because degeneracy can make this basis primal infeasible.
        """
        if not self.basis.valid:
            return
        state = self.hs.HighsBasisStatus
        basis = self.hs.HighsBasis()
        basis.col_status = [
            state.kBasic if status != state.kBasic else (state.kZero if free else state.kLower)
            for status, free in zip(self.basis.row_status, self.free, strict=True)
        ]
        rows = [state.kBasic] * len(active)
        for index, status in zip(np.flatnonzero(active), self.basis.col_status, strict=True):
            if status == state.kBasic:
                rows[index] = state.kUpper
        basis.row_status = rows
        if self.original.setBasis(basis) != self.hs.HighsStatus.kOk:
            self.original.setBasis()

    def solve(self, hint: Estimate) -> tuple[Solution, Certificate] | None:
        lp = self.lp
        # Widen the restricted feasible region on retries. These guesses never
        # change the original LP or its native fallback session.
        for threshold in (1e-5, 1e-6, 1e-7):
            keep = self.free | (hint.variables > threshold)
            binding = self.equality | (hint.slacks < threshold)
            self.columns = int(keep.sum())
            values = self._minimize(
                self.a[:, keep], lp.cost[keep], lp.bounds[keep, 0], lp.rhs, binding
            )
            if values is None:
                continue
            x = np.zeros_like(lp.cost)
            x[keep] = values
            # Restrict the dual independently. The prices returned by the
            # primal restriction need not price the omitted columns correctly.
            slack = lp.rhs - self.a @ x
            for margin in (1e-5, 1e-3):
                active = self.equality | (slack <= 10 * margin)
                tight = self.free | (x > margin)
                prices = self._minimize(
                    -self.a[active].T.tocsr(),
                    lp.rhs[active],
                    np.where(self.equality[active], -np.inf, 0.0),
                    lp.cost,
                    tight,
                )
                if prices is None:
                    continue
                w = np.zeros_like(lp.rhs)
                w[active] = prices
                check = _certificate(lp, x, w)
                if check.valid:
                    self._seed_update(active)
                    return Solution(
                        tuple(x.tolist()), "highs-screened", tuple(w.tolist())
                    ), check
        return None


class ScreenedHighsBackend(HighsBackend):
    """Try a sparse interior estimate and certified HiGHS subproblems.

    Install stevfns[screened]. The screen targets large continuous planning
    LPs with free or nonnegative columns and no finite upper bounds. Smaller
    LPs and incompatible bounds go directly to HiGHS. A failed estimate or
    certificate also falls back to the unmodified LP. No solution is reused
    without checking the current costs, limits, and all original equations.
    """

    def __init__(self, *, min_columns: int = 25_000, log_file: str | None = None) -> None:
        if min_columns < 0:
            raise ValueError("min_columns must be nonnegative")
        options: dict[str, Any] = {
            "solver": "simplex",
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "output_flag": False,
        }
        if log_file:
            options.update(output_flag=True, log_to_console=False, log_file=log_file)
        super().__init__(**options)
        self._min_columns = min_columns
        self.last_run: ScreeningStats | None = None

    def _eligible(self, lp: LinearProgram) -> bool:
        return bool(
            len(lp.cost) >= self._min_columns
            and len(lp.rhs)
            and lp.matrix.nnz <= 12 * len(lp.cost)
            and np.all((lp.bounds[:, 0] == 0) | np.isneginf(lp.bounds[:, 0]))
            and np.isposinf(lp.bounds[:, 1]).all()
            and (lp.inequalities or np.any(lp.bounds[:, 0] == 0))
        )

    def _solve_session(self, session: _Session, reused: bool) -> Solution:
        hint = None
        attempt = None
        timing = 0.0
        eligible = self._eligible(session.lp)
        trials = _Trials(session, self._options)
        if eligible and not reused:
            start = perf_counter()
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    hint = estimate(
                        trials.a, session.lp.rhs, session.lp.cost, trials.free, trials.equality
                    )
            except (FloatingPointError, RuntimeError):
                # No estimate is required for the original LP.
                hint = None
            timing = perf_counter() - start
            if hint is not None:
                attempt = trials.solve(hint)

        if attempt is not None:
            solution, certificate = attempt
            method = "screened"
        else:
            start = session.h.getRunTime()
            solution = session.solve()
            trials.elapsed += session.h.getRunTime() - start
            trials.solves += 1
            certificate = None
            method = "updated" if reused else ("fallback" if eligible else "direct")
        self.last_run = ScreeningStats(
            method,
            hint.iterations if hint else 0,
            hint.system_size if hint else 0,
            trials.columns,
            trials.solves,
            timing,
            trials.elapsed,
            certificate,
        )
        return solution

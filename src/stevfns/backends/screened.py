"""Opt-in active-set screening and full LP optimality checks for large sparse LPs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from stevfns.model import Model, Variable
from stevfns.solution import OptimizationError, Solution, UnsupportedModelError

from ._interior import Estimate, estimate
from ._linear import LinearProgram
from ._newton import Factorization, Indices, Mask, Vector
from ._piecewise import linearize, project
from .highs import HighsBackend, _LinearSession, _Session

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
    auxiliary_columns: int = 0
    auxiliary_rows: int = 0
    certified_estimate_prices: bool = False
    corrected_estimate: bool = False
    correction_rows: int = 0
    refined_estimate: bool = False
    refined_prices: bool = False
    trimmed_columns: int = 0
    rescale_attempted: bool = False


def _certificate(lp: LinearProgram, x: Vector, w: Vector) -> Certificate:
    """Check every column and row, including omitted variables and zero prices.

    For the library's residual convention, s = b - Ax and r = c + Aᵀw.
    Weak duality gives -bᵀw + min rᵀx over the original variable bounds.
    The absolute products catch cancellations in the signed objective gap.
    """
    s = lp.rhs - lp.matrix @ x
    r = lp.cost + lp.matrix.T @ w
    if not all(np.isfinite(v).all() for v in (x, w, s, r)):
        return Certificate(np.inf, np.inf, np.inf, np.inf)

    lower, upper = lp.bounds.T
    no_lower, no_upper = np.isneginf(lower), np.isposinf(upper)
    # Pick the bound that minimizes reduced cost. With a missing bound,
    # explicitly check the required sign, including both signs on free x.
    value = np.where(((r >= 0) & ~no_lower) | no_upper, lower, upper)
    value = np.where(np.isfinite(value), value, 0.0)

    def worst(values: Vector) -> float:
        return float(np.max(values, initial=0.0))

    return Certificate(
        primal=max(worst(lower - x), worst(x - upper), worst(-s), worst(abs(s[lp.equalities]))),
        dual=max(worst(-w[lp.inequalities]), worst(-r[no_upper]), worst(r[no_lower])),
        gap=abs(float(lp.cost @ x + lp.rhs @ w - r @ value)),
        complementarity=float(abs((x - value) * r).sum() + abs(s * w).sum()),
    )


class _StandardForm:
    """For trials only, write x = offset + sign * v with v nonnegative or free."""

    def __init__(self, lp: LinearProgram) -> None:
        a = lp.matrix
        b, c = lp.rhs, lp.cost
        lower, upper = lp.bounds.astype(float, copy=False).T
        has_lower, has_upper = np.isfinite(lower), np.isfinite(upper)
        self.offset: Vector | None = None
        self.caps: Indices = np.empty(0, dtype=np.intp)
        if has_upper.any() or np.any(has_lower & (lower != 0)):
            from scipy import sparse

            # Fixed columns contribute constants to the objective and RHS.
            self.offset = np.where(has_lower, lower, np.where(has_upper, upper, 0.0))
            self.columns = j = np.flatnonzero(lower != upper)
            self.sign = np.where(has_upper[j] & ~has_lower[j], -1.0, 1.0)
            b = b - a @ self.offset
            c = c[j] * self.sign
            a = a[:, j]
            a.data *= self.sign[a.indices]
            # Reflect upper-only variables. Two finite bounds need one
            # additional row in v. The original LP never sees these rows.
            indices = np.flatnonzero(has_upper[j] & has_lower[j])
            self.caps = caps = j[indices]
            if len(caps):
                rows = np.arange(len(caps))
                limits = sparse.csr_matrix(
                    (np.ones(len(caps)), (rows, indices)), shape=(len(caps), len(j))
                )
                a = sparse.vstack((a, limits), format="csr")
                b = np.concatenate((b, upper[caps] - lower[caps]))
            self.free = ~(has_upper[j] | has_lower[j])
        else:
            self.free = ~has_lower
        if np.any(a.data == 0):
            a = a.copy()
            a.eliminate_zeros()
        self.a, self.b, self.c = a, b, c
        self.equality = np.zeros(len(b), dtype=bool)
        self.equality[lp.equalities] = True

    def recover(self, values: Vector) -> Vector:
        if self.offset is None:
            return values
        x = self.offset.copy()
        x[self.columns] += self.sign * values
        return x

    def removable(self, x: Vector) -> Vector:
        """Distance toward zero or the nearest bound, in standard coordinates."""
        distance = abs(x)
        if self.offset is not None:
            # An offset can put the origin between the current value and
            # the bound. Never move a decision through or away from zero.
            distance += np.minimum(0.0, self.offset[self.columns] * self.sign)
        return np.maximum(distance, 0.0)


def _rescaled_estimate(form: _StandardForm) -> Estimate | None:
    """Retry a stalled PARDISO estimate in different primal units."""
    # With Av <= b in standard form, solve for y = scale * v instead.
    # The objective scales with y, so prices keep their original units.
    # A small power of two shifts tiny decisions away from the absolute
    # regularization floor without rounding the input coefficients.
    scale = 16.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            hint = estimate(form.a, scale * form.b, form.c, form.free, form.equality, "pardiso")
            if hint is None or hint.point is None:
                return None
            point, pair = hint.refined_point, hint.refined_pair
            return replace(
                hint,
                point=hint.point / scale,
                refined_point=None if point is None else point / scale,
                refined_pair=None if pair is None else (pair[0] / scale, pair[1]),
            )
    except (FloatingPointError, RuntimeError):
        return None


def _ray_support(
    form: _StandardForm, x: Vector, distance: Vector
) -> tuple[Indices, Indices, csr_matrix]:
    """Discard columns that cannot grow indefinitely at zero objective cost.

    For a proposed increase of absolute magnitudes, a row with only
    positive terms would eventually exceed its upper limit. Equality
    rows with only negative terms cannot change either. Removing the
    affected columns can expose more such rows. This only reduces the
    work of the secondary LP, which enforces the actual ray conditions.
    """
    cols = np.flatnonzero((form.c == 0) & (distance > 1e-7))
    matrix = form.a[:, cols]
    matrix.data *= np.sign(x[cols])[matrix.indices]
    rows = np.flatnonzero(np.diff(matrix.indptr))
    matrix = matrix[rows]
    for _ in range(12):
        if not len(rows):
            break
        positive = np.add.reduceat(matrix.data > 0, matrix.indptr[:-1])
        blocked = (positive == np.diff(matrix.indptr)) | (form.equality[rows] & (positive == 0))
        if not blocked.any():
            break
        keep = np.ones(len(cols), dtype=bool)
        keep[matrix[blocked].indices] = False
        cols = cols[keep]
        matrix = matrix[:, keep]
        active = np.diff(matrix.indptr) > 0
        rows = rows[active]
        matrix = matrix[active]
    return cols, rows, matrix


def _largest_component(a: csr_matrix) -> int:
    """Count columns in the largest connected part of the row-column graph."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    m, n = a.shape
    # Vertices 0..n-1 are columns, followed by the rows. One direction
    # suffices for undirected connectivity. Never form the product AᵀA.
    indptr = np.pad(a.indptr, (n, 0))
    graph = csr_matrix((a.data, a.indices, indptr), shape=(n + m, n + m))
    _, labels = connected_components(graph, directed=False)
    return int(np.max(np.bincount(labels[:n]), initial=0))


class _Trials:
    """Track screening and native solves. Failed restrictions never rule out a full LP."""

    def __init__(self, session: _LinearSession, options: dict[str, Any]) -> None:
        self.original = session.h
        self.hs = session._hs
        self.options = options
        self.lp = session.lp
        self.elapsed = 0.0
        self.rescale_s: float | None = None
        self.trimmed = 0
        self.solves = 0
        self.columns = 0
        self.remaining = max(2000, len(self.lp.cost))
        self.basis: Any = None
        self.deferred: tuple[LinearProgram, Vector] | None = None
        self.corrected = False
        self.correction_rows = 0
        self.refined = False
        self.refined_prices = False

    def full(self, session: _LinearSession) -> tuple[Solution, Certificate | None]:
        """Confirm a borderline infeasibility on the unmodified LP from a cold basis."""
        h = session.h
        start = h.getRunTime()
        self.solves += 1
        try:
            return session.solve(), None
        except OptimizationError as exc:
            if (
                exc.status != "infeasible"
                or not 0 < h.getInfo().max_primal_infeasibility <= 1e-7
            ):
                raise
        finally:
            self.elapsed += h.getRunTime() - start

        # Postsolve can leave a nearly feasible basis that simplex cannot
        # repair at 1e-9. Discard it before retrying at the same tolerances.
        status, presolve = h.getOptionValue("presolve")
        session._check(status)
        session._check(h.clearSolver())
        session._check(h.setOptionValue("presolve", "off"))
        start = h.getRunTime()
        self.solves += 1
        result = session.solve()
        self.elapsed += h.getRunTime() - start
        session._check(h.setOptionValue("presolve", presolve))
        assert result.duals is not None
        check = _certificate(session.lp, np.asarray(result.values), np.asarray(result.duals))
        if not check.valid:
            raise OptimizationError("invalid_solution", "Uncertified solution after retry")
        return result, check

    def _minimize(
        self,
        a: csr_matrix,
        c: Vector,
        lower: Vector,
        b: Vector,
        equality: Mask,
        *,
        upper: Vector | None = None,
        pivot_limit: int | None = None,
        tighter_primal: bool = False,
        presolve: bool = True,
        save_basis: bool = False,
    ) -> Vector | None:
        """Solve min cᵀx, Ax ≤ b with the indicated equalities and bounds."""
        if self.remaining <= 0 or not len(c):
            return None
        hs = self.hs
        h = hs.Highs()
        ok = hs.HighsStatus.kOk
        limit = self.remaining if pivot_limit is None else min(self.remaining, pivot_limit)
        options = {
            **self.options,
            "presolve": "on" if presolve else "off",
            "simplex_iteration_limit": limit,
        }
        if tighter_primal:
            options["primal_feasibility_tolerance"] *= 0.5
        for key, value in options.items():
            if h.setOptionValue(key, value) != ok:
                return None
        if upper is None:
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
        if save_basis:
            self.basis = h.getBasis()
        return np.asarray(result.col_value) if result.value_valid else None

    def _seed_update(self, form: _StandardForm, active: Mask) -> None:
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
        cols = [
            state.kBasic if status != state.kBasic else (state.kZero if free else state.kLower)
            for status, free in zip(self.basis.row_status, form.free, strict=True)
        ]
        if form.offset is not None:
            original = [state.kLower] * len(self.lp.cost)
            for j, sign, value in zip(form.columns, form.sign, cols, strict=True):
                original[j] = state.kUpper if sign < 0 and value == state.kLower else value
            cols = original
        rows = [state.kBasic] * len(self.lp.rhs)
        for index, status in zip(np.flatnonzero(active), self.basis.col_status, strict=True):
            if status != state.kBasic:
                continue
            if index < len(rows):
                rows[index] = state.kUpper
            else:
                column = form.caps[int(index) - len(rows)]
                if cols[column] != state.kBasic:
                    return
                cols[column] = state.kUpper
        basis.col_status = cols
        basis.row_status = rows
        if self.original.setBasis(basis) != self.hs.HighsStatus.kOk:
            self.original.setBasis()

    def price(
        self, lp: LinearProgram, form: _StandardForm, x: Vector
    ) -> tuple[Vector, Certificate] | None:
        """Solve the restricted dual and transfer its basis after certification."""
        a, b, c = form.a, form.b, form.c
        original = form.recover(x)
        slack = b - a @ x
        for margin in (1e-5, 1e-3):
            active = form.equality | (slack <= 10 * margin)
            tight = form.free | (x > margin)
            prices = self._minimize(
                -a[active].T.tocsr(),
                b[active],
                np.where(form.equality[active], -np.inf, 0.0),
                c,
                tight,
                save_basis=True,
            )
            if prices is None:
                continue
            w = np.zeros_like(b)
            w[active] = prices
            w = w[: len(lp.rhs)]
            check = _certificate(lp, original, w)
            if check.valid:
                self._seed_update(form, active)
                return w, check
        return None

    def _trim(self, form: _StandardForm, x: Vector) -> Vector | None:
        """Remove excess activity along unbounded, zero-cost directions.

        On such a ray an interior point can have arbitrarily large unused
        capacity. For nonnegative reductions d and the signed columns B,
        Bd <= 0 allows growth in the opposite direction without limit.
        The other inequality, -Bd <= slack, preserves feasibility when
        subtracting d. Enforce Bd = 0 on every equality.
        """
        from scipy import sparse

        distance = form.removable(x)
        if not np.any((form.c == 0) & (distance > 1e-7)):
            return None
        cols, rows, matrix = _ray_support(form, x, distance)
        if not len(cols):
            return None
        amount = distance[cols]
        if len(rows):
            equality = form.equality[rows]
            limits = rows[~equality]
            slack = form.b[limits] - form.a[limits] @ x
            # A small existing residual may already be within tolerance.
            # Do not let it grow. Recheck the original LP after the move.
            movement = self._minimize(
                sparse.vstack((matrix, -matrix[~equality]), format="csr"),
                -np.ones(len(cols)),
                np.zeros(len(cols)),
                np.concatenate((np.zeros(len(rows)), np.maximum(0.0, slack))),
                np.concatenate((equality, np.zeros(len(limits), dtype=bool))),
                upper=amount,
                pivot_limit=1000,
            )
            if (
                movement is None
                or not np.isfinite(movement).all()
                or np.any(movement < 0)
                or np.any(movement - amount > 1e-9)
            ):
                return None
            # A basic value can overshoot its bound by a few ulps. A
            # single shorter step keeps the direction and its equalities.
            # Clamping components independently could break a stock balance.
            over = movement > amount
            if over.any():
                step = np.min(amount[over] / movement[over])
                movement = movement * np.nextafter(step, 0.0)
                if np.any(movement > amount):
                    return None
            change = matrix @ movement
            if (
                not np.isfinite(change).all()
                or np.any(change > 1e-9)
                or np.any(change[equality] < -1e-9)
            ):
                return None
            amount = movement
        if not np.any(amount > 1e-7):
            return None
        proposal = x.copy()
        proposal[cols] -= np.sign(x[cols]) * amount
        return proposal

    def _certify_prices(
        self, form: _StandardForm, x: Vector, prices: Vector, *, trim: bool = False
    ) -> tuple[Solution, Certificate] | None:
        """Test prices after removing caps and restoring all original bounds."""
        original = form.recover(x)
        w = prices[: len(self.lp.rhs)]
        check = _certificate(self.lp, original, w)
        if not (check.valid and check.dual <= 1e-9):
            return None
        if trim:
            # A numerical failure in this optional tie-break must not
            # discard the solution that already passed the economic tests.
            try:
                with np.errstate(over="raise", invalid="raise"):
                    proposal = self._trim(form, x)
            except (RuntimeError, FloatingPointError):
                proposal = None
            if proposal is not None:
                adjusted = form.recover(proposal)
                tested = _certificate(self.lp, adjusted, w)
                if tested.valid and tested.dual <= 1e-9:
                    self.trimmed = int(np.count_nonzero(abs(adjusted - original) > 1e-7))
                    x, original, check = proposal, adjusted, tested
        # A trial basis need not be dual feasible on the original LP.
        # Prepare a dual basis only on reuse. Updates mutate rhs in place.
        self.deferred = (replace(self.lp, rhs=self.lp.rhs.copy()), x)
        return Solution(tuple(original.tolist()), "highs-screened", tuple(w.tolist())), check

    def _move(
        self,
        form: _StandardForm,
        x: Vector,
        residual: Vector,
        allowed: Mask,
        rows: Mask,
        budget: int,
        *,
        wider: bool,
    ) -> Vector | None:
        """Find a minimum-change correction for the selected rows.

        Write x = x₀ + p - n, with p, n ≥ 0. Minimize sum(p + n) so the
        zero correction starts dual feasible. Moving a decision absent
        from these rows only increases this objective, so leave it at x₀.
        """
        from scipy import sparse

        selected = form.a if rows.all() else form.a[rows]
        keep = np.zeros_like(allowed)
        keep[selected.indices] = True
        keep &= allowed
        self.columns = n = int(keep.sum())
        if not n:
            return None
        a = selected[:, keep]
        # For nonnegative variables n ≤ x₀ is sufficient. An optimal
        # correction never increases and decreases the same variable.
        upper = np.full(2 * n, np.inf)
        upper[n:] = np.where(form.free[keep], np.inf, x[keep])
        step = self._minimize(
            sparse.hstack((a, -a), format="csr"),
            np.ones(2 * n),
            np.zeros(2 * n),
            residual[rows],
            form.equality[rows],
            upper=upper,
            pivot_limit=budget,
            tighter_primal=wider,
            presolve=False,
        )
        if step is None:
            return None
        candidate = x.copy()
        candidate[keep] += step[:n] - step[n:]
        return candidate

    def _correct(
        self, form: _StandardForm, hint: Estimate
    ) -> tuple[Solution, Certificate] | None:
        """Generate violated rows, then certify the original economic LP."""
        if hint.point is None or hint.prices is None:
            return None
        x = hint.point
        w = hint.prices[: len(self.lp.rhs)]
        before = _certificate(self.lp, form.recover(x), w)
        if (
            before.dual > 1e-9
            or max(before.gap, before.primal, before.complementarity) > 1e-4
            or (x[~form.free] < 0).any()
        ):
            return None

        def violated(slack: Vector) -> Mask:
            return (slack < -1e-9) | (form.equality & (slack > 1e-9))

        residual = form.b - form.a @ x
        rows = violated(residual)
        needs_change = bool(rows.any())
        # Local retries spend up to 1,000 pivots in total. A retry on
        # every row starts from scratch, and even a small proportion of
        # disturbed balances can require thousands of pivots on a large
        # LP. Scale its reserve up to 0.5% of the columns, with a hard
        # cap so the economic trials keep most of the available work.
        retry = min(10_000, max(1000, len(x) // 200))
        stop = max(0, self.remaining - 1000 - retry)
        # Each trial starts at the same point. A slightly tighter
        # tolerance there leaves room for rounding when adding the move
        # back to a large flow. A zero move cannot benefit from a retry.
        for wider in (False, True):
            if wider and not needs_change:
                break
            if wider or not needs_change:
                rows[:] = True
            allowed = form.free | (hint.variables > (1e-7 if wider else 1e-5))
            reserve = 0 if wider else retry
            for _ in range(1 if wider else 12):
                budget = self.remaining - stop - reserve
                if budget <= 0:
                    break
                candidate = self._move(form, x, residual, allowed, rows, budget, wider=wider)
                if candidate is None:
                    break
                if not rows.all():
                    missing = violated(form.b - form.a @ candidate) & ~rows
                    if missing.any():
                        rows |= missing
                        continue
                result = self._certify_prices(form, candidate, hint.prices, trim=True)
                if result is not None:
                    self.correction_rows = int(rows.sum())
                    return result
                break
        return None

    def _correct_estimate(
        self, form: _StandardForm, hint: Estimate
    ) -> tuple[Solution, Certificate] | None:
        """Try refinements first, then the original point and prices."""
        if hint.refined_point is not None:
            # Do not discard the original estimate if moving the decisions
            # improved balance errors but disturbed a different condition.
            candidate = replace(hint, point=hint.refined_point)
            refined = self._correct(form, candidate)
            if refined is not None:
                self.corrected = self.refined = True
                return refined
        if hint.refined_pair is not None:
            point, prices = hint.refined_pair
            predicted = self._correct(form, replace(hint, point=point, prices=prices))
            if predicted is not None:
                self.corrected = self.refined = self.refined_prices = True
                return predicted
        corrected = self._correct(form, hint)
        if corrected is not None:
            self.corrected = True
        return corrected

    def solve(
        self, form: _StandardForm, hint: Estimate, factorization: Factorization
    ) -> tuple[Solution, Certificate] | None:
        corrected = self._correct_estimate(form, hint)
        if corrected is not None:
            return corrected
        # A joint prediction only exists close to convergence. Try a new
        # scaling once if none of the native corrections could certify it.
        if (
            factorization == "pardiso"
            and hint.refined_pair is not None
            and self.solves
            and self.remaining > 0
        ):
            start = perf_counter()
            retry = _rescaled_estimate(form)
            self.rescale_s = perf_counter() - start
            if retry is not None:
                corrected = self._correct_estimate(form, retry)
                if corrected is not None:
                    return corrected
        return self._restricted(form, hint)

    def _restricted(
        self, form: _StandardForm, hint: Estimate
    ) -> tuple[Solution, Certificate] | None:
        """Optimize the economic objective using the primary estimate."""
        a, b, c = form.a, form.b, form.c
        lower = np.where(form.free, -np.inf, 0.0)
        # Widen the restricted feasible region on retries. These guesses never
        # change the original LP or its native fallback session.
        # A slack and its price can both approach zero. Their ratio can
        # incorrectly label even a nonbinding inequality as an equality.
        # On the last PARDISO trial, keep only genuine equalities.
        thresholds = (
            ((1e-5, 1e-5), (1e-7, 1e-7), (1e-10, 0.0))
            if hint.prices is not None
            else ((1e-5, 1e-5), (1e-6, 1e-6), (1e-7, 1e-7))
        )
        for threshold, margin in thresholds:
            keep = form.free | (hint.variables > threshold)
            binding = form.equality | (hint.slacks < margin) if margin else form.equality
            self.columns = int(keep.sum())
            values = self._minimize(a[:, keep], c[keep], lower[keep], b, binding)
            if values is None:
                continue
            x = np.zeros_like(c)
            x[keep] = values
            if hint.prices is not None:
                certified = self._certify_prices(form, x, hint.prices)
                if certified is not None:
                    return certified
            # The primal restriction's own prices may misprice omitted columns.
            priced = self.price(self.lp, form, x)
            if priced is not None:
                w, check = priced
                original = form.recover(x)
                return Solution(
                    tuple(original.tolist()), "highs-screened", tuple(w.tolist())
                ), check
        return None


class ScreenedHighsBackend(HighsBackend):
    """Try a sparse interior estimate and certified HiGHS subproblems.

    Install stevfns[screened]. The screen targets large continuous planning
    LPs with arbitrary variable bounds. Smaller and dense LPs go directly
    to HiGHS. A failed estimate or certificate also falls back to the
    unmodified LP. For parallel CPU estimates, install stevfns[pardiso]
    and set factorization="pardiso". The default uses SciPy's SuperLU.

    Convex piecewise linear costs and inequalities involving
    maximum or absolute value can use an exact LP reformulation. Equality
    balances must be affine. Integer decisions are never relaxed.
    """

    def __init__(
        self,
        *,
        min_columns: int = 25_000,
        log_file: str | None = None,
        factorization: Factorization = "superlu",
    ) -> None:
        if min_columns < 0:
            raise ValueError("min_columns must be nonnegative")
        if factorization not in ("superlu", "pardiso"):
            raise ValueError("factorization must be 'superlu' or 'pardiso'")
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
        self._factorization = factorization
        self._deferred: tuple[LinearProgram, Vector] | None = None
        self._lifted_for: tuple[Variable, ...] | None = None
        self.last_run: ScreeningStats | None = None

    def _run(self, model: Model, session: _Session | None) -> tuple[Solution, _Session]:
        # Affine LPs pay no extra expression traversal. Only attempt a
        # reformulation when affine assembly rejects the original rules.
        previous = None
        if session is not None and model.variables is self._lifted_for:
            previous = session.model
        else:
            self._lifted_for = None
            try:
                return super()._run(model, session)
            except UnsupportedModelError:
                if any(v.state.kind != "continuous" for v in model.variables):
                    raise
                session = None
        lifted = linearize(model, previous)
        result, session = super()._run(lifted, session)
        original = project(model, lifted, result)
        self._lifted_for = model.variables
        if self.last_run is not None:
            self.last_run = replace(
                self.last_run,
                auxiliary_columns=len(lifted.variables) - len(model.variables),
                auxiliary_rows=len(lifted.rows) - len(model.rows),
            )
        return original, session

    def _eligible(self, lp: LinearProgram) -> bool:
        return bool(
            len(lp.cost) >= self._min_columns
            and len(lp.rhs)
            and lp.matrix.nnz <= 12 * len(lp.cost)
            and np.any(lp.bounds[:, 0] != lp.bounds[:, 1])
            and (lp.inequalities or np.isfinite(lp.bounds).any())
            and (self._min_columns == 0 or _largest_component(lp.matrix) >= self._min_columns)
        )

    def _solve_once(self, lp: LinearProgram) -> Solution:
        """Solve a preassembled LP without a model layout or reusable basis."""
        with self._lock:
            self._session = None
            self._lifted_for = None
            try:
                return self._solve_session(_LinearSession(lp, self._options), False)
            finally:
                self._deferred = None

    def _solve_session(self, session: _LinearSession, reused: bool) -> Solution:
        hint = None
        attempt = None
        timing = 0.0
        eligible = not reused and self._eligible(session.lp)
        trials = _Trials(session, self._options)
        deferred, self._deferred = self._deferred, None
        if reused and deferred is not None:
            # Only the basis may cross the update. Reoptimize the full new LP
            # below, even when the previous solution still appears feasible.
            prior, x = deferred
            trials.price(prior, _StandardForm(prior), x)
        if eligible:
            start = perf_counter()
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    form = _StandardForm(session.lp)
                    if not (form.free.all() and form.equality.all()):
                        hint = estimate(
                            form.a,
                            form.b,
                            form.c,
                            form.free,
                            form.equality,
                            self._factorization,
                        )
            except (FloatingPointError, RuntimeError):
                # No estimate is required for the original LP.
                hint = None
            timing = perf_counter() - start
            if hint is not None:
                attempt = trials.solve(form, hint, self._factorization)

        certificate: Certificate | None
        if attempt is not None:
            solution, certificate = attempt
            self._deferred = trials.deferred
            method = "screened"
        else:
            solution, certificate = trials.full(session)
            method = "updated" if reused else ("fallback" if eligible else "direct")
        self.last_run = ScreeningStats(
            method,
            hint.iterations if hint else 0,
            hint.system_size if hint else 0,
            trials.columns,
            trials.solves,
            timing + (trials.rescale_s or 0.0),
            trials.elapsed,
            certificate,
            certified_estimate_prices=trials.deferred is not None,
            corrected_estimate=trials.corrected,
            correction_rows=trials.correction_rows,
            refined_estimate=trials.refined,
            refined_prices=trials.refined_prices,
            trimmed_columns=trials.trimmed,
            rescale_attempted=trials.rescale_s is not None,
        )
        return solution

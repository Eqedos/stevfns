"""Interior estimates for screening. Only the original LP can certify a result."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ._newton import Factorization, Mask, NewtonSystem, Vector

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Estimate:
    """Small ratios suggest a variable at zero or an inequality at its limit."""

    variables: Vector
    slacks: Vector
    iterations: int
    system_size: int
    prices: Vector | None = None
    point: Vector | None = None
    refined_point: Vector | None = None
    refined_pair: tuple[Vector, Vector] | None = None


def _equilibrate(
    matrix: csr_matrix, rhs: Vector, cost: Vector
) -> tuple[csr_matrix, Vector, Vector, Vector, Vector]:
    """Apply six simultaneous infinity-norm row and column scaling passes."""
    scaled = matrix.copy()
    col = matrix.indices
    row = np.repeat(np.arange(len(rhs), dtype=np.int32), np.diff(matrix.indptr))
    r = np.ones_like(rhs)
    c = np.ones_like(cost)
    absolute = np.abs(matrix.data)
    for _ in range(6):
        values = absolute * c[col] * r[row]
        rn = np.maximum(0.001 * r * abs(rhs), 1e-12)
        cn = np.maximum(0.001 * c * abs(cost), 1e-12)
        np.maximum.at(rn, row, values)
        np.maximum.at(cn, col, values)
        r /= np.sqrt(rn)
        c /= np.sqrt(cn)
    # Balance primal and dual units without changing the equilibrated matrix.
    r /= 10
    c *= 10
    scaled.data *= c[col] * r[row]
    return scaled, rhs * r, cost * c, r, c


def _step(x: Vector, dx: Vector) -> float:
    return -1.0 / min(-1.0, float(np.min(dx / x)))


@dataclass
class _Direction:
    dx: Vector
    dw: Vector
    dz: Vector
    ds: Vector
    primal: float
    dual: float


@dataclass
class _Step:
    """One factorization shared by the affine and centering directions."""

    system: NewtonSystem
    free: Mask
    equality: Mask
    x: Vector
    w: Vector
    z: Vector
    s: Vector
    rd: Vector
    rp: Vector

    def direction(self, cx: Vector, cs: Vector) -> _Direction:
        dx, dw = self.system.solve(cx - self.z - self.rd, self.rp + self.s - cs)
        dz = cx - self.z - (self.z / self.x) * dx
        ds = cs - self.s - (self.s / self.w) * dw
        # Only nonnegative components restrict the step to the boundary.
        primal = min(
            _step(self.x, np.where(self.free, 0, dx)), _step(self.s + self.equality, ds)
        )
        dual = min(_step(self.w, np.where(self.equality, 0, dw)), _step(self.z + self.free, dz))
        return _Direction(dx, dw, dz, ds, primal, dual)

    def correct(self, gap: float, count: int) -> _Direction:
        """Mehrotra predictor-corrector with one optional centrality correction."""
        a = self.direction(np.zeros_like(self.z), np.zeros_like(self.s))
        tx = (self.x + a.primal * a.dx) * (self.z + a.dual * a.dz)
        ts = (self.s + a.primal * a.ds) * (self.w + a.dual * a.dw)
        ratio = float(tx.sum() + ts.sum()) / gap
        mu = gap / count
        target = mu * min(max(ratio, 0.0), 1.0) ** 3
        cx = np.where(self.free, 0, (target - a.dx * a.dz) / self.x)
        cs = np.where(self.equality, 0, (target - a.dw * a.ds) / self.w)
        d = self.direction(cx, cs)
        if min(d.primal, d.dual) > 0.96:
            return d

        # Try to extend both steps while avoiding extreme products. A failed
        # correction costs one triangular solve, never another factorization.
        ap = min(1.0, 0.995 * d.primal + 0.1)
        ad = min(1.0, 0.995 * d.dual + 0.1)
        tx = (self.x + ap * d.dx) * (self.z + ad * d.dz)
        ts = (self.s + ap * d.ds) * (self.w + ad * d.dw)
        bar = max(target, mu * 1e-4)

        def adjust(t: Vector) -> Vector:
            return np.maximum(np.clip(t, 0.1 * bar, 10 * bar) - t, -10 * bar)

        extra = self.direction(
            cx + np.where(self.free, 0, adjust(tx) / self.x),
            cs + np.where(self.equality, 0, adjust(ts) / self.w),
        )
        if (
            min(extra.primal, extra.dual) > 1.01 * min(d.primal, d.dual)
            and extra.primal + extra.dual > d.primal + d.dual
        ):
            return extra
        return d


def _start(values: Vector, unrestricted: Mask) -> Vector:
    return np.where(unrestricted, values, np.maximum(0.5, abs(values)) + 0.1)


def _continue_estimate(history: list[float], refinement: int | None = None) -> bool:
    """Budget extra blocks for convergence or a single change in regularization."""
    count = len(history)
    if count >= 320:
        return False
    if count < 160 or count % 32:
        return True
    # A change of scale can temporarily worsen the merit. Give it at
    # most two blocks to recover, still subject to the overall limit.
    if refinement is not None and count - refinement <= 64:
        return True
    # Large LPs can be close to a useful estimate at the original cutoff.
    # Compare block minima so one noisy step cannot force a full LP solve.
    return min(history[-32:]) <= 0.5 * min(history[-64:-32])


def _refine_point(
    hint: Estimate,
    system: NewtonSystem,
    matrix: csr_matrix,
    rhs: Vector,
    free: Mask,
    equality: Mask,
    row_scale: Vector,
    column_scale: Vector,
) -> Vector | None:
    """Try one feasibility step at the best iterate, keeping its prices.

    A late barrier step can lose accuracy on a dense balance. Recompute
    the primal residual in the original units and solve only for its
    effect. A larger diagonal penalty limits movement along almost-free
    directions. This is still a hint for HiGHS, never a returned plan.
    """
    if hint.point is None or hint.prices is None:
        return None

    def error(slack: Vector) -> float:
        return max(float(np.max(-slack)), float(np.max(abs(slack[equality]), initial=0)))

    slack = rhs - matrix @ hint.point
    before = error(slack)
    if before <= 1e-9:
        return None
    # Recover the diagonal ratios z/x and s/w, including the zero
    # entries on free columns and equality rows, from the stored hint.
    x = hint.point / column_scale
    w = hint.prices / row_scale
    d = np.divide(1.0, hint.variables, out=np.zeros_like(x), where=~free)
    s = hint.slacks * w
    rp = row_scale * slack - s
    d += 1e-6 / np.maximum(1.0, abs(x) / 10)
    q = hint.slacks + 1e-6 / np.maximum(1.0, abs(w) / 10)
    system.factor(d, q, 0.0, refine=True)
    dx, dw = system.solve(np.zeros_like(x), rp)
    ds = -hint.slacks * dw
    alpha = min(_step(np.where(free, 1.0, x), np.where(free, 0.0, dx)), _step(s + equality, ds))
    candidate = (x + (0.999 * alpha) * dx) * column_scale
    after = rhs - matrix @ candidate
    if (
        error(after) < before
        and abs(after * hint.prices).sum() <= abs(slack * hint.prices).sum()
    ):
        return candidate
    return None


def _refine_pair(
    hint: Estimate,
    system: NewtonSystem,
    matrix: csr_matrix,
    rhs: Vector,
    cost: Vector,
    free: Mask,
    equality: Mask,
    row_scale: Vector,
    column_scale: Vector,
) -> tuple[Vector, Vector] | None:
    """Reduce the barrier products, then repair feasibility with the same factors."""
    if hint.point is None or hint.prices is None:
        return None
    x = hint.point / column_scale
    w = hint.prices / row_scale
    d = np.divide(1.0, hint.variables, out=np.zeros_like(x), where=~free)
    z, s = d * x, hint.slacks * w
    # Recompute stationarity and balance in the units of the LP before
    # scaling the residuals. The predictor also moves the prices, so
    # use a smaller penalty than for the feasibility-only step.
    rd = (cost + matrix.T @ hint.prices) * column_scale - z
    rp = (rhs - matrix @ hint.point) * row_scale - s
    system.factor(
        d + 1e-7 / np.maximum(1.0, abs(x) / 10),
        hint.slacks + 1e-7 / np.maximum(1.0, abs(w) / 10),
        0.0,
        refine=True,
    )
    step = _Step(
        system, free, equality, np.where(free, 1.0, x), np.where(equality, 1.0, w), z, s, rd, rp
    )
    direction = step.direction(np.zeros_like(z), np.zeros_like(s))
    alpha = 0.995 * direction.primal
    y = (x + alpha * direction.dx) * column_scale
    prices = (w + (0.995 * direction.dual) * direction.dw) * row_scale
    # Regularization can leave a material residual on one dense row
    # even when most decisions are already very close to optimal.
    slack = s + alpha * direction.ds
    dx, dw = system.solve(np.zeros_like(x), (rhs - matrix @ y) * row_scale - slack)
    beta = min(
        _step(np.where(free, 1.0, y / column_scale), np.where(free, 0.0, dx)),
        _step(slack + equality, -hint.slacks * dw),
    )
    point = (y / column_scale + (0.999 * beta) * dx) * column_scale
    return point, prices


def estimate(
    matrix: csr_matrix,
    rhs: Vector,
    cost: Vector,
    free: Mask,
    equality: Mask,
    factorization: Factorization = "superlu",
) -> Estimate | None:
    """Propose an active set using the full continuous problem and both residuals.

    Minimize cᵀx with Ax + s = b and reduced costs z = c + Aᵀw.
    Free variables have z = 0. Equality rows have s = 0. In either
    case the associated multiplier is unrestricted. The barrier is only a
    guide. Keep the best usable estimate if later steps become unstable.
    """
    a, b, c, row_scale, column_scale = _equilibrate(matrix, rhs, cost)
    at = a.T.tocsr()
    system = NewtonSystem(a, free, equality, factorization)
    system.factor((~free).astype(float), (~equality).astype(float), 1e-6)
    x, _ = system.solve(np.zeros_like(c), b)
    w = -system.solve(c, np.zeros_like(b))[1]
    z = _start(c + at @ w, free)
    s = _start(b - a @ x, equality)
    z[free], s[equality] = 0.0, 0.0
    x, w = _start(x, free), _start(w, equality)
    count = int(np.count_nonzero(~free) + np.count_nonzero(~equality))
    best = None
    score = np.inf
    goal = 1e-8 if factorization == "pardiso" else 1e-5
    refinement: int | None = None
    history: list[float] = []
    while True:
        iteration = len(history)
        rd, rp = c + at @ w - z, b - a @ x - s
        gap = float(x @ z + w @ s)
        error = max(float(abs(rd).max()), float(abs(rp).max()))
        objective_gap = abs(float(c @ x + b @ w))
        if factorization == "pardiso" and gap < 1e-4:
            # A scaled residual can stall near machine precision on a
            # large flow while complementarity keeps improving. Price
            # each component in objective units without cancellation.
            # Keep the maximum residual too, even at zero prices.
            impact = float(abs(x * rd).sum() + abs(w * rp).sum())
            merit = max(gap, objective_gap, impact, error)
        else:
            merit = max(gap, objective_gap, 100 * error)
        if not np.isfinite(merit) or gap <= 0:
            break
        if merit < min(score, 0.1):
            score = merit
            best = Estimate(
                x / (z + free),
                s / np.where(equality, 1.0, w),
                iteration,
                system.size,
                w * row_scale if factorization == "pardiso" else None,
                x * column_scale if factorization == "pardiso" else None,
            )
            if merit <= goal:
                break
        # The objective gap is gap + xᵀrd + wᵀrp. The last two terms can
        # cancel each other. Look at both magnitudes before a large price
        # or decision amplifies a small perturbation and stalls the search.
        # At the first usable gap, refine even if both signed products
        # are small. Waiting for them to grow can lose a good active set
        # in one poorly scaled Newton step.
        if (
            factorization == "pardiso"
            and refinement is None
            and score > 1e-5
            and gap < 1.0
            and (gap < 0.1 or abs(x @ rd) + abs(w @ rp) > 0.1 * gap)
        ):
            refinement = iteration
        if refinement is not None and score > 1e-5:
            patience = 64
        elif factorization == "pardiso" and 5e-8 < score <= 1e-4 and gap < 1e-7:
            # Barrier products can fall below the certificate threshold
            # several steps before residuals on dense rows follow.
            patience = 12
        else:
            patience = 6
        if best is not None and (iteration - best.iterations > patience or merit > score * 100):
            break
        history.append(merit)
        if not _continue_estimate(history, refinement):
            break

        positive = np.where(free, 1.0, x)
        prices = np.where(equality, 1.0, w)
        try:
            if refinement is not None:
                # Keep the standard regularization on small entries.
                # Bound the product with each signed component by 1e-8.
                d = z / positive + 1e-9 / np.maximum(1.0, abs(x) / 10)
                q = s / prices + 1e-9 / np.maximum(1.0, abs(w) / 10)
                system.factor(d, q, 0.0, refine=True)
            else:
                system.factor(z / positive, s / prices, 1e-9, 1e-8 if gap < 0.003 else 0.0)
            step = _Step(system, free, equality, positive, prices, z, s, rd, rp)
            direction = step.correct(gap, count)
        except (RuntimeError, FloatingPointError):
            break
        ap, ad = 0.995 * direction.primal, 0.995 * direction.dual
        x += ap * direction.dx
        s += ap * direction.ds
        w += ad * direction.dw
        z += ad * direction.dz
    if best is not None and factorization == "pardiso" and score > goal:
        try:
            point = _refine_point(
                best, system, matrix, rhs, free, equality, row_scale, column_scale
            )
        except (RuntimeError, FloatingPointError):
            # A failure in the optional extra factorization cannot
            # invalidate the previous estimate or the full LP.
            point = None
        if point is not None:
            best = replace(best, refined_point=point)
        # The gap and the absolute residual impact can each contribute
        # half the 1e-7 certificate budget. Farther than 1e-4, move on
        # to the economic subproblems instead of predicting again.
        if 5e-8 < score <= 1e-4:
            try:
                pair = _refine_pair(
                    best, system, matrix, rhs, cost, free, equality, row_scale, column_scale
                )
            except (RuntimeError, FloatingPointError):
                pair = None
            if pair is not None:
                best = replace(best, refined_pair=pair)
    return best

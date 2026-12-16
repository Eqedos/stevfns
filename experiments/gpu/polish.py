"""Use price guesses to propose an active set. Accept only a checked optimum."""

from time import perf_counter

import numpy as np
import scipy.optimize as opt
from dispatch import SIZES, check
from gpu import setup, steps
from linked import ZONES, bounds, linked_costs, linked_matrices, profiles


def polish(problem, guess, threshold, primal=None, *, out=None):
    """Try fixing variables, then verify primal and dual bounds on the full LP."""
    c, a, rhs, box = (problem[k] for k in ("c", "A_eq", "b_eq", "bounds"))
    assert (box[:, 0] == 0).all()
    upper = box[:, 1]
    shifted = c - a.T @ guess
    active = np.abs(shifted) <= threshold
    if primal is not None:
        # A price signal alone can misclassify slow-moving storage variables.
        proposed = np.where(shifted < 0, upper, 0.0)
        active |= np.abs(primal - proposed) > 1e-11
    initial_free = int(active.sum())
    for attempt in range(4):
        if attempt == 3:
            active[:] = True
        fixed = np.where((~active) & (shifted < 0), upper, 0.0)
        if not active.any():
            active[:] = True
            fixed[:] = 0.0
        r = opt.linprog(
            shifted[active], A_eq=a[:, active], b_eq=rhs - a @ fixed, bounds=box[active]
        )
        if not r.success:
            active[:] = True
            continue
        x = fixed
        x[active] = r.x
        y = guess + r.eqlin.marginals
        reduced = c - a.T @ y
        value = c @ x
        dual = rhs @ y + np.minimum(reduced, 0) @ upper
        if abs(value - dual) < 1e-6:
            check(problem, x)
            if out is not None:
                out[:] = x
            return value, initial_free, int(active.sum()), attempt + 1, abs(value - dual)
        # Restore columns with a reduced cost contradicting the proposed fixing.
        active |= reduced * shifted < 0
    raise ValueError("Failed to polish to the requested gap")


def trial(
    device, pipeline, d, p, iterations=1000, threshold=0.02, fee=3.9, guard=True, engine=None
):
    start = perf_counter()
    if engine is None:
        states, links = steps(device, pipeline, d, p, (iterations,), linked=True)
    else:
        states, links = engine(d, p, iterations)
    lower, upper, schedule = bounds(d, p, states[0], links[0], return_schedule=True)
    build = fee * d.shape[1] * SIZES
    keep = SIZES[lower + build <= (upper + build).min() + 1e-6]
    split = perf_counter()
    problem = linked_matrices(d, p)
    best = np.inf
    stats = []
    for k in keep:
        problem["bounds"][: d.size, 1] = k
        lam = states[0, k, ..., 3].astype(float).ravel() / d.shape[0]
        # Keep a known feasible point in the restricted LP. Raw GPU iterates can
        # violate balances even when they appear to be exactly on a bound.
        primal = np.concatenate([block[k].ravel() for block in schedule])
        value, *info = polish(problem, lam, threshold / d.shape[0], primal if guard else None)
        stats.append(info)
        best = min(best, value + build[k])
    return best, stats, (split - start, perf_counter() - split, perf_counter() - start)


if __name__ == "__main__":
    d, p = profiles(4, 168)
    device, pipeline = setup(d.shape[1], ZONES)
    ref = min(linked_costs(d, p, SIZES) + 3.9 * d.shape[1] * SIZES)
    for iterations in [300, 1000]:
        for threshold in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
            value, stats, times = trial(device, pipeline, d, p, iterations, threshold)
            assert abs(value - ref) < 1e-6
            print(iterations, threshold, stats, np.round(times, 4))

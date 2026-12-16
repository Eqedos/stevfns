"""Reproduce CPU experiments. Run with the STEVFNs gpu dependency group."""

import argparse
import gc
from time import perf_counter

import highspy as hs
import numpy as np
import scipy.optimize as opt
from dispatch import FEE, SIZES, check, data, direct, matrices, network, trial
from screen import screen


def build_highs(problem):
    h = hs.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.addCols(len(problem["c"]), problem["c"], *problem["bounds"].T, 0, [], [], [])
    m = problem["A_eq"]
    rhs = problem["b_eq"]
    h.addRows(m.shape[0], rhs, rhs, m.nnz, m.indptr, m.indices, m.data)
    return h


def cuts(demand, price, fee, warm=True, assemble=matrices):
    """Integer master with six choices. Use dual bounds from continuous recourse."""
    n = demand.size
    build = fee * demand.shape[1]
    problem = assemble(demand, price)
    if warm:
        h = build_highs(problem)
    # Dispatch costs are nonnegative for these data.
    lower = build * SIZES
    incumbent = np.inf
    history = []
    while incumbent > lower.min() + 1e-6:
        k = SIZES[lower.argmin()]
        problem["bounds"][:n, 1] = k
        if warm:
            h.changeColsBounds(
                n, np.arange(n, dtype=np.int32), np.zeros(n), np.full(n, k, dtype=float)
            )
        else:
            h = build_highs(problem)
        h.run()
        assert h.getModelStatus() == hs.HighsModelStatus.kOptimal
        sol = h.getSolution()
        x = np.asarray(sol.col_value)
        y = np.asarray(sol.row_dual)
        check(problem, x)
        cost = problem["c"] @ x + build * k
        reduced = problem["c"] - problem["A_eq"].T @ y
        dual = (
            problem["b_eq"] @ y + np.minimum(0, reduced) @ problem["bounds"][:, 1] + build * k
        )
        assert abs(dual - cost) < 1e-6
        slope = build + np.minimum(reduced[:n], 0).sum()
        lower = np.maximum(lower, dual + slope * (SIZES - k))
        history.append(int(k))
        assert len(history) <= len(SIZES)
        if cost < incumbent:
            incumbent = cost
            best = int(k)
    return best, incumbent, history


def fixed_costs(demand, price, choices):
    """Solve selected dispatch LPs independently to check the bounds."""
    problem = matrices(demand, price)
    values = []
    for k in choices:
        problem["bounds"][: demand.size, 1] = k
        res = opt.linprog(**problem)
        assert res.success, res.message
        check(problem, res.x)
        values.append(res.fun)
    return np.array(values)


def profile(repeat):
    trial(network(*data(48, 2)))
    print("Case | compile | assembly + unpack | linprog | verify | total | direct (s) | cost")
    for hours, scenarios, storage, fee in [
        (8760, 2, False, None),
        (8760, 2, True, None),
        (720, 12, True, 0.8),
    ]:
        d, p = data(hours, scenarios)
        n = network(d, p, storage, fee)
        t = []
        for _ in range(repeat):
            gc.collect()
            times, value = trial(n)
            t.append(times)
        direct_times = []
        for _ in range(repeat):
            elapsed, ref = direct(d, p, storage, fee, False)
            direct_times.append(elapsed)
            assert abs(value - ref) < 1e-5
        print(
            (hours, scenarios, storage, fee),
            np.round(np.median(t, axis=0), 4),
            round(float(np.median(direct_times)), 4),
            round(value, 5),
        )


def planning(repeat):
    d, p = data(720, 12)
    ref = fixed_costs(d, p, SIZES)
    cost = ref + FEE * len(p) * SIZES
    print("Enumerated plan costs", cost)
    assert cost.argmin() == 3
    # Include a real tie to exercise the exact fallback.
    tie_fee = (ref[3] - ref[4]) / len(p)
    durations = []
    for _ in range(repeat):
        start = perf_counter()
        checkpoints = screen(d, p)
        durations.append(perf_counter() - start)
    print("Screen only, median seconds", np.median(durations))
    for fee in (FEE, tie_fee):
        build = fee * len(p) * SIZES
        for iteration, (lower, upper) in checkpoints.items():
            assert np.all(lower <= ref + 1e-6)
            assert np.all(upper >= ref - 1e-6)
            lb, ub = lower + build, upper + build
            active = SIZES[lb <= ub.min() + 1e-6]
            print(
                f"fee={fee:.7f}, step={iteration}, survivors={active}, "
                f"lower={lb.min():.4f}, upper={ub.min():.4f}"
            )
            assert (ref + build).argmin() in active
        if fee == FEE:
            assert list(active) == [3]
        else:
            assert {3, 4}.issubset(active)
    for warm in (False, True):
        durations = []
        for _ in range(repeat):
            start = perf_counter()
            winner, value, history = cuts(d, p, FEE, warm)
            durations.append(perf_counter() - start)
            assert winner == cost.argmin()
            assert abs(value - cost.min()) < 1e-6
        print(f"HiGHS cuts warm={warm}, path={history}, seconds={np.median(durations):.4f}")
    durations = []
    for _ in range(repeat):
        elapsed, value = direct(d, p, True, FEE, True)
        durations.append(elapsed)
        assert abs(value - cost.min()) < 1e-6
    print(f"Direct SciPy MILP seconds={np.median(durations):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--only", choices=["planning", "profile"])
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.only != "planning":
        profile(args.repeat)
    if args.only != "profile":
        planning(args.repeat)

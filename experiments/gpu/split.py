"""After screening, split the exact dispatch by scenario using one shared topology."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numba as nb
import numpy as np
from compare import cuts
from dispatch import FEE, SIZES
from end_to_end import host_engine
from fast_bounds import fast_bounds
from forest import dispatch, finish, topology
from gpu import setup, steps
from linked import ZONES, linked_matrices, profiles
from polish import polish
from windows import proposals


def split_trial(
    device,
    pipeline,
    d,
    p,
    pool=None,
    engine=None,
    iterations=1000,
    threshold=0.02,
    fee=FEE,
    *,
    use_forest=True,
    dispatch_out=None,
    presolve=False,
    workers=1,
):
    """Optionally store the winning FP64 dispatch in per-scenario LP order."""
    start = perf_counter()
    scenarios = d.shape[0] // ZONES
    columns = ZONES * d.shape[1]
    if dispatch_out is not None and (
        dispatch_out.shape != (scenarios, 4 * columns - ZONES) or dispatch_out.dtype != float
    ):
        raise ValueError("Expected one FP64 vector per scenario")
    if presolve:
        if engine is not host_engine:
            raise ValueError("Presolve requires the native CPU screen")
        minimum = d.min()
        if (
            d.shape != p.shape
            or len(d) % ZONES
            or not (minimum >= 0 and d.max() <= 10)
            or not np.isfinite(p).all()
            or not p.max() <= 5
        ):
            raise ValueError("Expected complete rings with sufficient backup")
        # At a uniform price of 5, storing or transferring energy has
        # positive reduced cost. The resulting cut is tight at k=0.
        slope = fee * d.shape[1] - (5 - p).sum() / len(d)
        if slope > 1e-6:
            if dispatch_out is not None:
                dispatch_out.fill(0)
                dispatch_out[:, columns : 2 * columns] = d.reshape(scenarios, columns)
            cost = 5 * d.sum() / len(d)
            elapsed = perf_counter() - start
            return 0, cost, (elapsed, 0.0, elapsed)
        # Free capacity can reproduce every smaller plan. Otherwise solve
        # only the levels where the load can fall below cheap capacity.
        first = len(SIZES) - 1 if fee == 0 else min(int(minimum) + 1, len(SIZES) - 1)
        states, links = host_engine(d, p, iterations, first)
    elif engine is None:
        states, links = steps(device, pipeline, d, p, (iterations,), linked=True)
    else:
        states, links = engine(d, p, iterations)
    lower, upper, schedule = fast_bounds(d, p, states[0], links[0])
    build = fee * d.shape[1] * SIZES
    keep = SIZES[lower + build <= min(upper + build) + 1e-6]
    if presolve and fee == 0:
        keep = SIZES[-1:]
    mid = perf_counter()
    template = linked_matrices(d[:ZONES], p[:ZONES])
    matrix = template["A_eq"]
    graph = topology(matrix) if use_forest else None
    csr = matrix.indptr, matrix.indices, matrix.data
    capacities = {}
    solutions = {}
    if dispatch_out is not None:
        solutions = {
            k: dispatch_out if len(keep) == 1 else np.empty_like(dispatch_out) for k in keep
        }
    for k in keep:
        capacities[k] = template["bounds"].copy()
        capacities[k][:columns, 1] = k

    windows = {}
    if graph is not None and pool is not None and workers > scenarios:
        windows = proposals(pool, workers, d, p, states[0], links[0], keep)

    def scenario_lp(k, region):
        # Shallow copy shares the read-only CSR topology.
        problem = template.copy()
        problem["b_eq"] = d[region].ravel()
        problem["c"] = template["c"].copy()
        problem["c"][:columns] = p[region].ravel() / ZONES
        problem["bounds"] = capacities[k]
        return problem

    def solve_job(job):
        k, s = job
        region = slice(s * ZONES, (s + 1) * ZONES)
        state = states[0, k, region]
        out = solutions[k][s] if solutions else None
        if graph is not None:
            if (proposal := windows.get(job)) is not None:
                x, price = proposal
                value = finish(scenario_lp(k, region), graph, x, price=price, out=out)
                if value is not None:
                    return value
            # Raw PDHG flows propose a basis only. The solver rebuilds
            # feasible flows in FP64 and checks the entire original LP.
            value = dispatch(
                graph,
                csr,
                template["c"],
                capacities[k][:, 1],
                d[region],
                p[region],
                state,
                links[0, k, region],
                out,
            )
            if value is not None:
                return value
        problem = scenario_lp(k, region)
        lam = state[..., 3].astype(float).ravel() / ZONES
        primal = np.concatenate([block[k, region].ravel() for block in schedule])
        return polish(problem, lam, threshold / ZONES, primal, out=out)[0]

    jobs = [(k, s) for k in keep for s in range(scenarios)]
    results = map(solve_job, jobs) if pool is None else pool.map(solve_job, jobs)
    cost = np.asarray(list(results)).reshape(-1, scenarios).mean(axis=1)
    pick = (cost + build[keep]).argmin()
    if dispatch_out is not None and len(keep) > 1:
        dispatch_out[:] = solutions[keep[pick]]
    end = perf_counter()
    return keep[pick], cost[pick] + build[keep[pick]], (mid - start, end - mid, end - start)


if __name__ == "__main__":
    nb.set_num_threads(min(nb.get_num_threads(), 8))
    device, pipeline = setup(168, ZONES)
    for scenarios in (4, 16):
        d, p = profiles(scenarios, 168)
        k, target, _ = cuts(d, p, FEE, assemble=linked_matrices)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for workers in [None, pool]:
                history = {"CPU": [], "GPU": []}
                for rep in range(8):
                    for name in ("CPU", "GPU") if rep % 2 else ("GPU", "CPU"):
                        engine = host_engine if name == "CPU" else None
                        choice, value, times = split_trial(
                            device, pipeline, d, p, workers, engine
                        )
                        assert choice == k
                        assert abs(value - target) < 1e-6
                        if rep:
                            history[name].append(times)
                for name, records in history.items():
                    print(
                        scenarios,
                        name,
                        "threads",
                        4 if workers else 1,
                        "median screen / polish / total",
                        np.median(records, axis=0),
                        "range",
                        np.min(records, axis=0)[2],
                        np.max(records, axis=0)[2],
                    )

"""Benchmark a scenario-split HiGHS or TZ-HiGHS master against a checked report."""

import argparse
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter

import highspy as hs
import numpy as np
from compare import build_highs
from dispatch import FEE, SIZES, check
from linked import ZONES, linked_matrices, profiles
from report import load, revision, save_report


def distribution():
    """Both distributions provide the same module and need separate environments."""
    packages = {}
    for name in ("highspy", "tz-highspy"):
        with suppress(PackageNotFoundError):
            packages[name] = version(name)
    if len(packages) != 1:
        raise RuntimeError("Install exactly one of highspy and tz-highspy")
    return packages


def plan(d, p, pool, solver="simplex", fee=FEE, zones=ZONES):
    """Share one sparse matrix and reuse a basis per scenario across capacities."""
    if zones < 2 or not len(d) or len(d) % zones or d.shape != p.shape:
        raise ValueError("Expected complete rings with matching demand and prices")
    n = zones * d.shape[1]
    scenarios = len(d) // zones
    template = linked_matrices(d[:zones], p[:zones], zones)

    def prepare(s):
        region = slice(s * zones, (s + 1) * zones)
        problem = template.copy()
        problem["b_eq"] = d[region].ravel()
        problem["c"] = template["c"].copy()
        problem["c"][:n] = p[region].ravel() / zones
        problem["bounds"] = template["bounds"].copy()
        h = build_highs(problem)
        if h.setOptionValue("solver", solver) != hs.HighsStatus.kOk:
            raise RuntimeError(f"Unavailable solver {solver}. HiPO requires matching extras.")
        return h, problem

    instances = list(pool.map(prepare, range(scenarios)))
    columns = np.arange(n, dtype=np.int32)
    zero = np.zeros(n)

    def solve(instance):
        h, problem = instance
        if h.changeColsBounds(n, columns, zero, upper) != hs.HighsStatus.kOk:
            raise RuntimeError("Could not update generation bounds")
        problem["bounds"][:n, 1] = k
        status = h.run()
        if (
            status == hs.HighsStatus.kError
            or h.getModelStatus() != hs.HighsModelStatus.kOptimal
        ):
            raise RuntimeError(f"Nonoptimal solve for capacity {k}")
        solution = h.getSolution()
        x = np.asarray(solution.col_value)
        y = np.asarray(solution.row_dual)
        check(problem, x)
        cost = problem["c"] @ x
        reduced = problem["c"] - problem["A_eq"].T @ y
        dual = problem["b_eq"] @ y + np.minimum(reduced, 0) @ problem["bounds"][:, 1]
        if not abs(dual - cost) < 1e-6:
            raise RuntimeError(f"Failed primal-dual check at capacity {k}")
        return cost, dual, np.minimum(0, reduced[:n]).sum()

    investment = fee * d.shape[1] * SIZES
    incumbent, choice = np.inf, None
    # Nonnegative operating costs for the benchmark profiles.
    lower = np.zeros((scenarios, len(SIZES)))
    history = []
    while True:
        estimates = lower.mean(axis=0) + investment
        if choice is not None and incumbent <= estimates.min() + 1e-6:
            return choice, float(incumbent), history
        k = int(SIZES[estimates.argmin()])
        if k in history:
            raise RuntimeError("No progress in the capacity master")
        history.append(k)
        upper = np.full(n, float(k))
        costs, duals, slopes = np.asarray(list(pool.map(solve, instances))).T
        value = costs.mean() + investment[k]
        if value < incumbent:
            incumbent, choice = value, k
        lower = np.maximum(lower, duals[:, None] + slopes[:, None] * (SIZES - k))


def measure(report, solver, workers):
    settings = report["settings"]
    zones = settings["zones"]
    cases = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case in report["cases"]:
            scenarios = case["scenarios"]
            d, p = profiles(scenarios, settings["hours"], settings["seed"], zones)
            target = case["reference"]
            times = []
            for _ in range(settings["repeats"] + 1):
                start = perf_counter()
                k, value, history = plan(d, p, pool, solver, settings.get("fee", FEE), zones)
                times.append(perf_counter() - start)
                if k != target["choice"] or not abs(value - target["objective"]) < 1e-6:
                    raise RuntimeError("Planning answer differs from the reference")
            elapsed = median(times[1:])
            cases.append(
                {
                    "scenarios": scenarios,
                    "choice": k,
                    "objective": value,
                    "plans": history,
                    "first_call_s": times[0],
                    "samples_s": times[1:],
                    "median_s": elapsed,
                }
            )
            print(
                f"{scenarios} scenarios, size {k}, cost {value:.8f}, {1000 * elapsed:.2f} ms",
                flush=True,
            )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--solver", choices=("simplex", "hipo"), default="simplex")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    if args.output.exists():
        parser.error("Choose a new output file")
    report = load(args.reference)
    settings = report["settings"]
    workers = settings["finish_workers"] if args.workers is None else args.workers
    if workers < 1:
        parser.error("Use at least one worker")
    package = distribution()
    print(package, args.solver, workers, "workers, first call excluded", flush=True)
    result = {
        "utc": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "revision": revision(),
        "reference_revision": report.get("revision"),
        "python": platform.python_version(),
        "packages": {**package, "numpy": version("numpy"), "scipy": version("scipy")},
        "solver": args.solver,
        "workers": workers,
        "threads_per_solver": 1,
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "settings": {
            "fee": settings.get("fee", FEE),
            **{k: settings[k] for k in ("seed", "zones", "hours", "repeats")},
        },
        "cases": measure(report, args.solver, workers),
    }
    save_report(args.output, result)


if __name__ == "__main__":
    main()

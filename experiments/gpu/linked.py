"""Eight interconnected locations. A capacity decision adds k units per location."""

from time import perf_counter

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
from dispatch import ETA, SIZES, check, matrices
from gpu import setup, steps
from screen import repair

ZONES = 8


def profiles(scenarios, hours, seed=23):
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    shift = np.arange(ZONES)[None, :, None] * (np.pi / 4)
    demand = (
        5
        + 2.5 * np.sin(t * (np.pi / 12) + shift)
        + rng.uniform(-0.8, 0.8, (scenarios, ZONES, hours))
    )
    price = (
        1
        + 0.3 * np.cos(t * 0.043 + shift)
        + rng.uniform(-0.05, 0.05, (scenarios, ZONES, hours))
    )
    return demand.reshape(-1, hours), price.reshape(-1, hours)


def neighbor(x, direction):
    row = x.reshape(*x.shape[:-2], -1, ZONES, x.shape[-1])
    return np.roll(row, direction, axis=-2).reshape(x.shape)


def linked_matrices(d, p):
    """One block of the linked dispatch LP per scenario, sharing no dispatch variables."""
    m = d.shape[0]
    n = d.size
    problem = matrices(d, p[0])
    problem["c"][:n] = p.ravel() / m
    problem["c"] = np.r_[problem["c"], np.full(n, 0.02 / m)]
    problem["bounds"] = np.vstack([problem["bounds"], np.tile([0.0, 1.5], (n, 1))])
    source = neighbor(np.arange(n).reshape(d.shape), 1).ravel()
    transport = sp.csr_matrix(
        (np.full(n, 0.98), (np.arange(n), source)), shape=(n, n)
    ) - sp.eye(n)
    problem["A_eq"] = sp.hstack([problem["A_eq"], transport], format="csr")
    return problem


def linked_costs(d, p, plans):
    """Exact LP per plan, reporting mean cost per zone across scenarios."""
    problem = linked_matrices(d, p)
    n = d.size
    values = []
    for k in plans:
        problem["bounds"][:n, 1] = k
        r = opt.linprog(**problem)
        assert r.success, r.message
        check(problem, r.x)
        values.append(r.fun)
    return np.array(values)


def cut_bounds(common, slope):
    # Candidate prices x target capacities x scenarios x zones.
    cuts = common[:, None, :] + slope[:, None, :] * SIZES[None, :, None]
    return (
        cuts.reshape(len(SIZES), len(SIZES), -1, ZONES).mean(axis=-1).max(axis=0).mean(axis=-1)
    )


def bounds(d, p, block, links, return_schedule=False):
    # Valid Lagrangian bound. Zone prices in the same scenario must stay together.
    lam = block[..., 3].astype(float)
    stock = block[..., :-1, 2].astype(float)
    slope = np.minimum(0, p - lam).sum(axis=-1)
    common = (d * lam + 10 * np.minimum(0, 5 - lam)).sum(axis=-1)
    common += 15 * np.minimum(0, lam[..., :-1] - ETA * lam[..., 1:]).sum(axis=-1)
    common += 1.5 * np.minimum(0, 0.02 + lam - 0.98 * neighbor(lam, -1)).sum(axis=-1)
    lower = cut_bounds(common, slope)
    f = np.clip(links.astype(float), 0, 1.5)
    adjusted = d + f - 0.98 * neighbor(f, 1)
    base, peak, inventory = repair(adjusted, p, stock, return_schedule=True)
    upper = (p * base + 5 * peak + 0.02 * f).sum(axis=-1).mean(axis=1)
    if return_schedule:
        return lower, upper, (base, peak, inventory, f)
    return lower, upper


def experiment(repeat=5):
    d, p = profiles(4, 168)
    hours = d.shape[1]
    fee = 3.9
    setup_time = perf_counter()
    device, pipeline = setup(hours, ZONES)
    print("Setup", perf_counter() - setup_time)
    t = perf_counter()
    ref = linked_costs(d, p, SIZES)
    print("All exact LPs s", perf_counter() - t, "values", ref)
    build = fee * hours * SIZES
    print("With investment", ref + build)
    for iterations in [300, 1000]:
        records = []
        for rep in range(repeat + 1):
            t = perf_counter()
            out, links = steps(device, pipeline, d, p, (iterations,), linked=True)
            read = perf_counter()
            lo, hi = bounds(d, p, out[0], links[0])
            tested = perf_counter()
            assert np.all(lo <= ref + 1e-6)
            assert np.all(hi >= ref - 1e-6)
            keep = SIZES[lo + build <= (hi + build).min() + 1e-6]
            exact = linked_costs(d, p, keep)
            finish = perf_counter()
            assert abs((exact + build[keep]).min() - (ref + build).min()) < 1e-6
            if rep:
                records.append(
                    (read - t, tested - read, tested - t, finish - tested, finish - t)
                )
        print(
            iterations,
            "bounds",
            lo + build,
            hi + build,
            "keep",
            keep,
            "median submit / bound / screen / polish / hybrid",
            np.median(records, axis=0),
        )


if __name__ == "__main__":
    experiment()

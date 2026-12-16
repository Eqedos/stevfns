"""Synthetic LP in three forms: STEVFNs, sparse HiGHS, and batched arrays."""

from time import perf_counter

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

import stevfns as st
from stevfns.solution import verify

ETA = 0.992
SIZES = np.arange(6)
FEE = 3.9


def data(hours, scenarios):
    t = np.arange(hours)
    rng = np.random.default_rng(23)
    demand = 5 + 2.5 * np.sin(t * (np.pi / 12)) + rng.uniform(-0.8, 0.8, (scenarios, hours))
    price = 1 + 0.3 * np.cos(t * 0.043)
    return demand, price


def network(demand, price, storage=True, fee=None, integer=False):
    scenarios, hours = demand.shape
    n = st.Network(range(hours), scenarios={str(i): 1 / scenarios for i in range(scenarios)})
    base = st.State("base", upper=5)
    peak = st.State("peak", upper=10)
    if fee is not None:
        units = st.State(
            "units", upper=5, kind="integer" if integer else "continuous", shared=True
        )
        n.add_resource("capacity", balance="curtail")
        ports = {f"c{i}": st.Arrow(units, i) for i in range(hours)}
        n.add(
            "investment",
            st.Process("investment", outputs=ports, cost=fee * hours * units),
            times=[0],
            connections=dict.fromkeys(ports, "capacity"),
        )
    n.add_process(
        "plant",
        inputs={"capacity": base} if fee is not None else {},
        outputs={"grid": base + peak},
        cost=st.Parameter(lambda t, s: price[t]) * base + 5 * peak,
    )
    n.add_process("load", inputs={"grid": st.Parameter(lambda t, s: demand[int(s), t])})
    if storage:
        inventory = st.State("inventory", upper=15)
        n.add_process(
            "store",
            inputs={"grid": inventory},
            outputs={"grid": st.Arrow(ETA * inventory, 1)},
            times=range(hours - 1),
        )
    return n


def matrices(demand, price, storage=True, fee=None, integer=False):
    """Same LP with contiguous column blocks. All times within a scenario are adjacent."""
    scenarios, hours = demand.shape
    n = hours * scenarios
    eye = sp.eye(n, format="csr")
    blocks = [eye, eye]
    bounds = [(0, 5)] * n + [(0, 10)] * n
    costs = [np.tile(price, scenarios) / scenarios, np.full(n, 5.0 / scenarios)]
    if storage:
        carry = sp.diags([-1.0, ETA], [0, -1], shape=(hours, hours - 1), format="csr")
        blocks.append(sp.kron(sp.eye(scenarios), carry, format="csr"))
        bounds.extend([(0, 15)] * (n - scenarios))
        costs.append(np.zeros(n - scenarios))
    options = {}
    if fee is not None:
        column = sp.csr_matrix(-np.ones((n, 1)))
        blocks.append(sp.csr_matrix((n, 1)))
        limit = sp.hstack([eye, sp.csr_matrix((n, len(bounds) - n)), column], format="csr")
        options.update(A_ub=limit, b_ub=np.zeros(n))
        if integer:
            options["integrality"] = [0] * len(bounds) + [1]
        bounds.append((0, 5))
        costs.append(np.array([fee * hours]))
    return dict(
        c=np.concatenate(costs),
        A_eq=sp.hstack(blocks, format="csr"),
        b_eq=demand.ravel(),
        bounds=np.asarray(bounds, dtype=float),
        **options,
    )


def check(problem, x):
    assert np.isfinite(x).all()
    assert np.max(abs(problem["A_eq"] @ x - problem["b_eq"])) < 1e-6
    assert np.max(problem["bounds"][:, 0] - x) < 1e-6
    assert np.max(x - problem["bounds"][:, 1]) < 1e-6
    if "A_ub" in problem:
        assert np.max(problem["A_ub"] @ x - problem["b_ub"]) < 1e-6
    if "integrality" in problem:
        assert abs(x[-1] - round(x[-1])) < 1e-6


def trial(n):
    """Time the installed backend. The SciPy interval includes interface overhead."""
    solver_time = []
    original = opt.linprog

    def measured(**kwargs):
        t = perf_counter()
        result = original(**kwargs)
        solver_time.append(perf_counter() - t)
        return result

    t0 = perf_counter()
    model = n.compile()
    t1 = perf_counter()
    opt.linprog = measured
    try:
        solution = st.SciPyBackend().solve(model)
    finally:
        opt.linprog = original
    t2 = perf_counter()
    verify(model, solution, 1e-6)
    t3 = perf_counter()
    return (
        [t1 - t0, t2 - t1 - solver_time[0], solver_time[0], t3 - t2, t3 - t0],
        model.objective(solution.values),
    )


def direct(demand, price, storage, fee, integer):
    t = perf_counter()
    problem = matrices(demand, price, storage, fee, integer)
    result = opt.linprog(**problem, method="highs", options={"mip_rel_gap": 1e-9})
    assert result.success, result.message
    check(problem, result.x)
    assert abs(problem["c"] @ result.x - result.fun) < 1e-6
    return perf_counter() - t, result.fun

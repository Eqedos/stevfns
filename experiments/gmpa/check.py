"""Exercise sample translation with small, independent model fixtures."""

import math

import cvxpy as cp
import numpy as np
from adapter import Asset, Case, Endpoint, Expressions

import stevfns as st


def fixture() -> Case:
    dispatch = cp.Variable(3, nonneg=True, name="power")
    capacity = cp.Variable(1, nonneg=True, name="stock")
    imports = cp.Variable(3, nonneg=True, name="power")
    budget = cp.Parameter(1, nonneg=True, value=np.array([7.0]))
    weights = cp.Parameter((1, 1), value=np.array([[4.0]]))
    cost = cp.sum(weights @ capacity) + cp.sum(cp.multiply(2.0, dispatch))
    peak = cp.max(cp.hstack([dispatch[:2], dispatch[2:]]))
    supply = Asset(
        "power plant",
        cost,
        [
            Endpoint("limit", 0, True, capacity[0] - peak),
            Endpoint("carbon", 0, False, cp.sum(dispatch)),
        ],
    )
    other = Asset("imports", 10 * cp.sum(imports))
    demand = Asset("load", cp.Constant(0), [Endpoint("carbon", 0, True, budget[0], True)])
    balances = {("limit", 0): True, ("carbon", 0): True}
    for t, load in enumerate([1, 3, 4]):
        supply.endpoints.append(Endpoint("EL", t, True, dispatch[t]))
        other.endpoints.append(Endpoint("EL", t, True, imports[t]))
        demand.endpoints.append(Endpoint("EL", t, False, cp.Constant(load)))
        balances["EL", t] = False

    def select(name):
        budget.value = np.array([float(name)])

    return Case([supply, other, demand], balances, select)


def run() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for backend in (st.SciPyBackend(), st.CVXPYBackend()):
        case = fixture()
        network, decisions = case.network()
        first = network.optimize(backend=backend)
        assert math.isclose(first.objective, 36, abs_tol=1e-6)
        assert max(case.audit(first, decisions)) < 1e-6
        assert first.balances.xs("EL", level="resource").index.tolist() == [
            ("base", t) for t in range(3)
        ]
        case.select("4")
        second = network.optimize(backend=backend)
        assert math.isclose(second.objective, 54, abs_tol=1e-6)
        assert math.isclose(first.objective, 36, abs_tol=1e-6)
        assert max(case.audit(second, decisions)) < 1e-6
        with np.testing.assert_raises(ValueError):
            case.audit(first, decisions)
    # A free peak is valid only as a subtracted supply at a curtailing node.
    x = cp.Variable(2, nonneg=True)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).flow(1 - cp.max(x), surplus=False)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).flow(cp.max(x), surplus=True)
    with np.testing.assert_raises(st.UnsupportedModelError):
        Expressions("x", {}).convert(cp.Variable(2, integer=True))
    with np.testing.assert_raises(ValueError):
        Expressions("x", {}).convert(cp.Parameter(1))
    print("GMPA translation, directions, peak limits and budget updates passed.")


if __name__ == "__main__":
    run()

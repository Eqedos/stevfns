"""LP epigraphs must be exact in the direction of the original residual."""

import math

import pytest

import stevfns as st
from stevfns.backends._piecewise import linearize, project


def test_lift_is_private_and_inflated_cost_is_rejected():
    net = st.Network()
    x = st.State("_epigraph_1", lower=-5, upper=2)
    net.add_process("plan", cost=st.maximum(x - 3, -x - 3))
    model = net.compile()
    lifted = linearize(model)
    assert len(lifted.columns) == len(lifted.variables) == 2
    assert len(model.columns) == 1
    assert len(model.rows) == 0
    solution = st.SciPyBackend().solve(lifted)
    assert solution.values == pytest.approx([0, -3])
    assert project(model, lifted, solution).values == pytest.approx([0])
    inflated = st.Solution((0, -1), "test", (0, 0))
    with pytest.raises(st.OptimizationError, match="epigraph cost"):
        project(model, lifted, inflated)


def test_convex_piecewise_cost_and_limit_match_cvxpy_and_keep_prices_on_update():
    pytest.importorskip("highspy")
    data = [6]
    x = st.State("production", lower=-1, upper=9)
    y = st.State("imports")
    net = st.Network()
    net.add_process(
        "factory",
        outputs={"items": x},
        cost=st.maximum(2 * x - 1, 3 * x - 4) + 0.5 * abs(x - 3) + 10,
        limits=[st.maximum(x - 5, 1 - x)],
    )
    net.add_process("imports", outputs={"items": y}, cost=7 * y)
    net.add_process("order", inputs={"items": st.Parameter(lambda t, s: data[0])})
    backend = st.ScreenedHighsBackend(min_columns=0)
    first = net.optimize(backend=backend)
    assert backend.last_run.method == "screened"
    assert backend.last_run.auxiliary_columns == 3
    assert backend.last_run.auxiliary_rows == 6
    assert backend.last_run.certificate.valid
    assert first.solution.values == pytest.approx([5, 1])
    assert first.solution.duals == pytest.approx([3.5, 7])
    assert first.objective == pytest.approx(29)
    assert first.objective == pytest.approx(net.optimize().objective, abs=1e-6)
    data[0] = 4
    updated = net.optimize(backend=backend)
    assert backend.last_run.method == "updated"
    assert updated.solution.values == pytest.approx([4, 0])
    assert updated.solution.duals == pytest.approx([0, 3.5])
    assert updated.objective == pytest.approx(net.optimize().objective, abs=1e-6)
    assert first.objective == pytest.approx(29)
    assert len(first.model.variables) == 2
    assert len(first.model.rows) == 2


def test_concave_supply_and_convex_withdrawal_allow_curtailment():
    pytest.importorskip("highspy")
    net = st.Network()
    x = st.State("quantity", upper=10)
    y = st.State("adjustment", lower=-math.inf)
    net.add_process("seller", cost=x, outputs={"parts": 8 - st.maximum(8 - x, 0)})
    net.add_process("buyer", inputs={"parts": abs(y - 2) + 3}, cost=2 * abs(y - 1))
    net.set_balance("parts", "curtail")
    result = net.optimize(backend=st.ScreenedHighsBackend(min_columns=0))
    assert result.objective == pytest.approx(4)
    assert result.objective == pytest.approx(net.optimize().objective, abs=1e-6)
    assert result.solution.values == pytest.approx([4, 1])
    assert result.solution.duals == pytest.approx([1])
    assert abs(result.balances["net_inflow"].iloc[0]) < 1e-7
    net.set_balance("parts", "conserve")
    with pytest.raises(st.UnsupportedModelError, match="epigraph"):
        net.optimize(backend=st.ScreenedHighsBackend())


def test_scenario_weights_shared_state_and_negative_maximum():
    pytest.importorskip("highspy")
    net = st.Network(scenarios={"low": 0.3, "high": 0.7})
    x = st.State("x", lower=-10, upper=10, shared=True)
    aim = st.Parameter(lambda t, s: 1 if s == "low" else 5)
    net.add_process("target", cost=st.maximum(abs(x - aim) - 8, -10))
    r = net.optimize(backend=st.ScreenedHighsBackend(min_columns=0))
    assert r.objective == pytest.approx(-6.8)
    assert r.solution.values == pytest.approx([5])
    assert r.objective == pytest.approx(net.optimize().objective, abs=1e-6)


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: -abs(x),
        lambda x: st.maximum(x, 3) * -1,
        lambda x: abs(st.maximum(x, 1)),
        lambda x: x**2,
        lambda x: st.sqrt(x),
        lambda x: x * st.State("other"),
    ],
)
def test_reject_unsupported_directions_and_curvature(expression):
    net = st.Network()
    net.add_process("bad", cost=expression(st.State("x", upper=3)))
    with pytest.raises(st.UnsupportedModelError, match="epigraph"):
        linearize(net.compile())


def test_no_integer_relaxation_or_stale_linearization_after_sign_change():
    pytest.importorskip("highspy")
    price = [1]
    backend = st.ScreenedHighsBackend()
    n = st.Network()
    n.add_process("offer", cost=st.Parameter(lambda t, s: price[0]) * abs(st.State("v") - 1))
    assert n.optimize(backend=backend).objective == pytest.approx(0)
    price[0] = -1
    with pytest.raises(st.UnsupportedModelError, match="epigraph"):
        n.optimize(backend=backend)
    assert backend._session is None
    price[0] = 1
    n.add_process("count", cost=abs(st.State("count", kind="integer") - 0.5))
    with pytest.raises(st.UnsupportedModelError):
        n.optimize(backend=backend)

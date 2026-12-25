import math

import pytest

import stevfns as st
from stevfns.backends._linear import _accumulate


def test_index_states_in_first_use_order_when_accumulating_affine_terms():
    first, second, third = st.State("a"), st.State("b"), st.State("c")
    rule = 2 * (second + first) + third * 3 - 2 * second + 5
    slots = {}

    def column(state):
        return slots.setdefault(state.name, len(slots))

    coefficients = {}
    assert _accumulate(rule, -1, coefficients, column) == -5
    assert slots == {"b": 0, "a": 1, "c": 2}
    assert list(coefficients.items()) == [(0, 0), (1, -2), (2, -3)]
    with pytest.raises(st.UnsupportedModelError):
        _accumulate(first * second, 1, {}, column)
    with pytest.raises(st.UnsupportedModelError):
        _accumulate(first, 1, {})


@pytest.fixture(params=[st.SciPyBackend(), st.CVXPYBackend()], ids=["highs", "cvxpy"])
def backend(request):
    return request.param


def test_shared_build_decision_and_scenario_dispatch(backend):
    n = st.Network(scenarios={"low": 0.75, "high": 0.25})
    build = st.State("units", upper=3, kind="integer", shared=True)
    dispatch = st.State("dispatch")
    n.add_process(
        "plant",
        cost=6 * build + dispatch,
        outputs={"power": dispatch},
        limits=[dispatch - 5 * build],
    )
    n.add_process("imports", cost=4 * dispatch, outputs={"power": dispatch})
    demand = st.Parameter(lambda t, s: {"low": 4, "high": 9}[s])
    n.add_process("city", inputs={"power": demand})
    result = n.optimize(backend=backend)
    # Build one unit: 6 + .75*4 + .25*(5+4*4) = 14.25
    assert result.objective == pytest.approx(14.25)
    assert result.states.loc[("low", "plant", 0, "units"), "value"] == pytest.approx(1)
    assert result.states.loc[("high", "imports", 0, "dispatch"), "value"] == pytest.approx(4)
    assert result.balances["dual"].isna().all()
    assert result.process_costs.sum() == pytest.approx(result.objective)


def test_mixed_rows_duals_and_offset_prices(backend):
    n = st.Network()
    n.add_resource("fuel", balance="curtail")
    x = st.State("x")
    n.add_process("buy", outputs={"fuel": 2 * x + 1}, cost=4 * x + 1)
    n.add_process(
        "plant",
        inputs={"fuel": x},
        outputs={"power": st.Arrow(x, 1)},
        limits=[x - 10],
        cost=3 * x,
    )
    n.add_process("load", inputs={"power": 5}, times=[1])
    result = n.optimize(backend=backend)
    assert result.objective == pytest.approx(24)
    assert result.balances["dual"].tolist() == pytest.approx([2, 5], abs=1e-6)
    assert result.balances["curtailment"].max() == pytest.approx(0, abs=1e-6)


def test_signs_and_unbounded_lower_bound(backend):
    n = st.Network()
    x = st.State("x", lower=-math.inf, upper=4)
    n.add_process("meter", cost=-x / 2 + 5)
    result = n.optimize(backend=backend)
    assert result.objective == pytest.approx(3)
    assert result.states["value"].iloc[0] == pytest.approx(4)


def test_constant_only_balance(backend):
    n = st.Network()
    n.add_process("fixed", outputs={"fruit": 1}, cost=5)
    with pytest.raises(st.OptimizationError, match="infeasible"):
        n.optimize(backend=backend)
    n.add_process("load", inputs={"fruit": 1})
    assert n.optimize(backend=backend).objective == pytest.approx(5)


def test_infeasible_and_unbounded(backend):
    n = st.Network()
    x = st.State("x")
    n.add_process("test", cost=-x)
    with pytest.raises(st.OptimizationError, match="unbounded"):
        n.optimize(backend=backend)
    n.add_process("load", inputs={"fruit": 1})
    with pytest.raises(st.OptimizationError, match="infeasible"):
        n.optimize(backend=backend)


def test_fixed_boundary_is_checked_alongside_cancelling_terms(backend):
    n = st.Network()
    x = st.State("dispatch")
    n.add_process("plant", cost=x, outputs={"power": x - x})
    n.add_process("load", inputs={"power": st.Arrow(1e-8, -1)})
    with pytest.raises(st.OptimizationError, match=r"Fixed conserve.*power.*1"):
        n.optimize(backend=backend)


def test_sparse_backend_rejects_nonlinear_terms():
    n = st.Network()
    n.add_process("test", cost=st.State("x") * st.State("y"))
    with pytest.raises(st.UnsupportedModelError, match="affine"):
        n.optimize(backend=st.SciPyBackend())


def test_larger_schedule_sparse_backend():
    n = st.Network(range(1000))
    supply = st.State("x", upper=10)
    n.add_process("plant", outputs={"grid": supply}, cost=2 * supply)
    n.add_process("load", inputs={"grid": st.Parameter(lambda t, s: t % 7)})
    result = n.optimize(backend=st.SciPyBackend(presolve=True))
    assert result.objective == pytest.approx(2 * sum(t % 7 for t in range(1000)))
    assert len(result.balances) == 1000


def test_reoptimize_after_parameter_change(backend):
    measurements = [1, 4]
    price = [2, 3]
    n = st.Network([0, 1])
    x = st.State("power")
    n.add_process("plant", outputs={"grid": x}, cost=st.Parameter(lambda t, s: price[t]) * x)
    n.add_process("demand", inputs={"grid": st.Parameter(lambda t, s: measurements[t])})
    first = n.optimize(backend=backend)
    measurements[:] = [5, 2]
    price[:] = [4, 7]
    second = n.optimize(backend=backend)
    assert first.objective == pytest.approx(14)
    assert second.objective == pytest.approx(34)
    assert first.balances["dual"].tolist() == pytest.approx([2, 3], abs=1e-6)
    assert second.balances["dual"].tolist() == pytest.approx([4, 7], abs=1e-6)


def test_inequality_only_rows_keep_duals_and_column_bounds(backend):
    n = st.Network([0, 1, 2])
    x = st.State("x", lower=-2, upper=10)
    y = st.State("y", lower=1, upper=3)
    cap = st.Parameter(lambda t, s: t + 2)
    n.add_process("sale", cost=y - 2 * x, limits=[x + y - cap])
    result = n.optimize(backend=backend)
    assert result.objective == pytest.approx(-9)
    assert result.solution.duals == pytest.approx([2, 2, 2], abs=1e-6)
    assert result.states["value"].tolist() == pytest.approx([1, 1, 2, 1, 3, 1], abs=1e-6)

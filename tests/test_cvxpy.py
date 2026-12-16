import pytest

import stevfns as st


def test_vector_dispatch_duals_and_delayed_output():
    n = st.Network([8, 9])
    a = st.State("cheap", upper=4)
    b = st.State("extra", upper=6)
    n.add_process("supply", outputs={"grid": st.Arrow(a + b, 2)}, cost=2 * a + 5 * b)
    demand = st.Parameter(lambda t, s: {10: 3, 11: 6}[t])
    n.add_process("load", inputs={"grid": demand}, times=[10, 11])
    result = n.optimize()
    assert result.objective == pytest.approx(24)
    assert result.states["value"].tolist() == pytest.approx([3, 0, 4, 2], abs=1e-6)
    assert result.balances["dual"].tolist() == pytest.approx([2, 5], abs=1e-6)
    assert result.balances["net_inflow"].tolist() == pytest.approx([0, 0], abs=1e-6)


def test_quadratic_withdrawal_and_concave_supply():
    n = st.Network()
    n.add_resource("power", balance="curtail")
    x, y = st.State("x", lower=2), st.State("y", upper=25)
    n.add_process("press", inputs={"power": x**2})
    n.add_process("plant", outputs={"power": st.sqrt(y)}, cost=y)
    result = n.optimize()
    assert result.objective == pytest.approx(16, abs=1e-5)
    assert result.balances["inflow"].iloc[0] == pytest.approx(4, abs=1e-6)


def test_non_affine_conservation_rejected_at_resource():
    n = st.Network()
    x = st.State("x")
    n.add_process("press", inputs={"power": x**2})
    with pytest.raises(st.UnsupportedModelError, match=r"power.*affine"):
        n.optimize()


def test_nonconvex_cost_rejected():
    n = st.Network()
    n.add_process("a", cost=-(st.State("x") ** 2))
    with pytest.raises(st.UnsupportedModelError, match="convex"):
        n.optimize()


def test_convex_cost_and_custom_solver_options():
    n = st.Network()
    x = st.State("x")
    n.add_process("unit", cost=(x - 4) ** 2 + st.maximum(abs(x - 4), 2))
    result = n.optimize(backend=st.CVXPYBackend("CLARABEL", max_iter=200))
    assert result.objective == pytest.approx(2)
    assert result.states["value"].iloc[0] == pytest.approx(4, abs=1e-4)


def test_unit_commitment_with_minimum_output():
    n = st.Network()
    on = st.State("on", kind="binary")
    q = st.State("q")
    n.add_process("unit", outputs={"grid": q}, cost=2 * on + q, limits=[3 * on - q, q - 5 * on])
    n.add_process("backup", outputs={"grid": q}, cost=4 * q)
    n.add_process("demand", inputs={"grid": 2})
    result = n.optimize()
    assert result.objective == pytest.approx(8)
    assert result.states.loc[("base", "unit", 0, "on"), "value"] == pytest.approx(0)
    assert result.balances["dual"].isna().all()


def test_fixed_network_and_statuses():
    n = st.Network()
    n.add_process("fixed", cost=4)
    assert n.optimize().objective == 4
    n.add_process("load", inputs={"water": 2})
    with pytest.raises(st.OptimizationError, match="infeasible"):
        n.optimize()
    n = st.Network()
    n.add_process("free", cost=-st.State("x"))
    with pytest.raises(st.OptimizationError, match="unbounded"):
        n.optimize()
    with pytest.raises(st.OptimizationError, match="UNKNOWN"):
        n.optimize(backend=st.CVXPYBackend("UNKNOWN"))


def test_vectorized_cost_sign_check_identifies_bad_time():
    n = st.Network([1, 2, 3])
    prices = st.Parameter(lambda t, s: -1 if t == 2 else 3)
    n.add_process("plant", cost=prices * st.State("power") ** 2)
    with pytest.raises(st.UnsupportedModelError, match=r"plant.*2.*convex"):
        n.optimize()


def test_vectorized_quadratic_cost_with_weighted_duals():
    n = st.Network(range(500), scenarios={"normal": 0.75, "peak": 0.25})
    x = st.State("power", upper=5)
    demand = st.Parameter(lambda t, s: (2 if s == "peak" else 1) + t % 2)
    n.add_process("supply", outputs={"grid": x}, cost=x**2, limits=[x - 4])
    n.add_process("load", inputs={"grid": demand})
    result = n.optimize()
    assert result.objective == pytest.approx(250 * (0.75 * (1 + 4) + 0.25 * (4 + 9)))
    prices = result.balances["dual"]
    assert prices["normal", "grid", 4] == pytest.approx(1.5, abs=1e-5)
    assert prices["peak", "grid", 5] == pytest.approx(1.5, abs=1e-5)
    assert prices["normal", "grid", 5] == pytest.approx(3, abs=1e-5)


def test_discrete_and_continuous_components_in_same_vector():
    n = st.Network([1, 2, 3])
    units = st.State("units", kind="integer")
    y = st.State("fraction")
    n.add_process("plant", cost=units + y, limits=[1.5 - units, 1.5 - y])
    result = n.optimize()
    assert result.objective == pytest.approx(10.5)
    assert result.states["value"].tolist() == pytest.approx([1.5, 2] * 3)

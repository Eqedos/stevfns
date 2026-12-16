"""The optional direct backend must re-solve changes and preserve snapshots."""

import math
from unittest.mock import patch

import pytest

import stevfns as st

pytest.importorskip("highspy")


def test_budget_and_prices_reuse_basis_and_preserve_row_duals():
    data = {"price": 2, "load": 6, "limit": 3}
    price = st.Parameter(lambda t, s: data["price"])
    load = st.Parameter(lambda t, s: data["load"])
    limit = st.Parameter(lambda t, s: data["limit"])
    production = st.State("output")
    network = st.Network()
    network.add_process(
        "base",
        cost=price * production + 1,
        outputs={"power": production},
        limits=[production - limit],
    )
    network.add_process("backup", cost=7 * production, outputs={"power": production})
    network.add_process("user", inputs={"power": load})
    backend = st.HighsBackend()
    first = network.optimize(backend=backend)
    assert first.objective == pytest.approx(28)
    assert first.solution.duals == pytest.approx([5, 7])
    with patch("stevfns.backends.highs.assemble", side_effect=AssertionError):
        data.update(price=4, load=8, limit=5)
        updated = network.optimize(backend=backend)
        repeated = network.optimize(backend=backend)
    assert updated.objective == pytest.approx(42)
    assert updated.solution.duals == pytest.approx([3, 7])
    assert updated.solution == repeated.solution
    assert first.objective == pytest.approx(28)
    assert first.model.rows[0].residual(first.solution.values) == pytest.approx(0)
    assert network.optimize(backend=st.SciPyBackend()).objective == pytest.approx(42)


def test_rebuild_after_matrix_and_layout_changes():
    factor = [1.0]
    x = st.State("x", lower=-math.inf)
    network = st.Network()
    network.add_process(
        "a", cost=3 * x, outputs={"stock": st.Parameter(lambda t, s: factor[0]) * x}
    )
    network.add_process("load", inputs={"stock": 6})
    backend = st.HighsBackend()
    assert network.optimize(backend=backend).objective == pytest.approx(18)
    factor[0] = 2.0
    assert network.optimize(backend=backend).objective == pytest.approx(9)
    network.add_process("other", outputs={"stock": 2})
    assert network.optimize(backend=backend).objective == pytest.approx(6)
    network.set_balance("stock", "curtail")
    assert network.optimize(backend=backend).objective == pytest.approx(6)


def test_multi_scenario_shared_columns_and_curtailment():
    net = st.Network(scenarios={"normal": 0.8, "peak": 0.2})
    units = st.State("capacity", shared=True, upper=10)
    net.add_process("plant", outputs={"power": units}, cost=units + 5)
    net.set_balance("power", "curtail")
    demand = {"normal": 2, "peak": 5}
    net.add_process("user", inputs={"power": st.Parameter(lambda t, s: demand[s])})
    backend = st.HighsBackend()
    for amount in (5, 9):
        demand["peak"] = amount
        result = net.optimize(backend=backend)
        assert result.solution.values == pytest.approx([amount])
        assert result.objective == pytest.approx(amount + 5)
        assert result.solution.duals == pytest.approx([0, 1])
        assert result.max_violation < 1e-6


def test_no_relaxation_and_no_stale_result_after_failure():
    backend = st.HighsBackend()
    demand = [1.0]
    x = st.State("x", upper=2)
    n = st.Network()
    n.add_process("sell", cost=x, outputs={"power": x})
    n.add_process("buy", inputs={"power": st.Parameter(lambda t, s: demand[0])})
    assert n.optimize(backend=backend).objective == pytest.approx(1)
    demand[0] = 5
    with pytest.raises(st.OptimizationError, match="infeasible"):
        n.optimize(backend=backend)
    demand[0] = 2
    assert n.optimize(backend=backend).objective == pytest.approx(2)
    n.add_process("discrete", cost=st.State("b", kind="binary"))
    with pytest.raises(st.UnsupportedModelError, match="continuous"):
        n.optimize(backend=backend)
    n = st.Network()
    n.add_process("quadratic", cost=x**2)
    with pytest.raises(st.UnsupportedModelError, match="affine"):
        n.optimize(backend=backend)


def test_empty_fixed_and_unbounded_problems():
    n = st.Network()
    n.add_process("fixed", cost=5)
    assert n.optimize(backend=st.HighsBackend()).objective == 5
    n.add_process("unbounded", cost=-st.State("x"))
    with pytest.raises(st.OptimizationError, match="unbounded"):
        n.optimize(backend=st.HighsBackend())
    n.add_process("unmet", inputs={"fruit": 1})
    with pytest.raises(st.OptimizationError, match="infeasible"):
        n.optimize(backend=st.HighsBackend())


def test_optional_dependency_and_invalid_solver_configuration():
    n = st.Network()
    x = st.State("x", upper=2)
    n.add_process("value", cost=-x)
    with (
        patch("stevfns.backends.highs.import_module", side_effect=ImportError),
        pytest.raises(ImportError, match=r"stevfns\[highs\]"),
    ):
        n.optimize(backend=st.HighsBackend())
    with pytest.raises(ValueError, match="Invalid HiGHS option"):
        n.optimize(backend=st.HighsBackend(invalid_option=True))
    assert n.optimize(backend=st.HighsBackend()).objective == pytest.approx(-2)


def test_changed_fixed_equalities_are_checked_before_reuse():
    data = [0.0]
    n = st.Network()
    n.add_process("load", inputs={"water": st.Parameter(lambda t, s: data[0])})
    n.add_process("cost", cost=st.State("purchase"))
    backend = st.HighsBackend()
    n.optimize(backend=backend)
    data[0] = 1e-8
    with pytest.raises(st.OptimizationError, match="Fixed conserve"):
        n.optimize(backend=backend)
